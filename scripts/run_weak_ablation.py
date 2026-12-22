"""Weak-form regularizer ablation on the saved encpatch TCR models.

A0 is the current L1-TCR solve. A1 replaces the L1 pull by weak causal
consistency. A2 keeps L1 and adds the weak term. Weights are chosen on the
validation split. The five encpatch training seeds are reused; the networks
are not retrained.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare_stdeform import load_cache
from scripts.run_small import Config, pick_device, split_data
from src.evaluate import _as_torch, _pair_scores, _relative_l2, reconstruct_weak_tcr
from src.model import NextFramePredictor
from src.radon import OperatorBank, interleaved_angles
from src.weak import default_side, gaussian_moments, operator_norm_sq, sequence_diagnostics

SEEDS = (42, 43, 44, 45, 46)
RATIOS = (0.01, 0.1, 1.0, 10.0)
# Guide ratios assume an L2 pointwise weight. This replica's alpha is an L1
# weight near 0.003, so those products can leave the weak term far below the
# data term. LIP_FRACTIONS sets gamma so that gamma * ||Phi||^2 is that
# fraction of ||A*A|| on the 12-angle operator.
LIP_FRACTIONS = (0.01, 0.1, 1.0, 10.0)
A1_GAMMAS = (0.01, 0.1, 1.0, 10.0, 100.0)
OUT = ROOT / "outputs" / "weak"


def load_models(seed, device):
    folder = ROOT / "outputs" / "clean" / "encpatch" / f"seed_{seed}"
    refine = NextFramePredictor(backbone="encpatch").to(device)
    pred = NextFramePredictor(backbone="encpatch").to(device)
    refine.load_state_dict(torch.load(folder / "refine.pt", map_location=device))
    pred.load_state_dict(torch.load(folder / "predict.pt", map_location=device))
    refine.eval()
    pred.eval()
    saved = json.loads((folder / "summary.json").read_text())
    return refine, pred, saved


def nrmse(gt, reco):
    values = []
    gt_np = gt.detach().cpu().numpy()
    reco_np = reco.detach().cpu().numpy()
    for sample in range(gt_np.shape[0]):
        scale = np.linalg.norm(gt_np[sample].ravel())
        values.append(float(np.linalg.norm((reco_np[sample] - gt_np[sample]).ravel()) / max(scale, 1e-8)))
    return float(np.mean(values))


def data_residual(bank, reco, sino_dyn, n_angles_dyn):
    n_frames = reco.shape[1]
    n_dynamic = n_frames - 2
    values = []
    per_time = []
    for local, time in enumerate(range(2, n_frames)):
        op = bank.get(interleaved_angles(time, n_angles_dyn, n_dynamic))
        diff = op.forward(reco[:, time]) - sino_dyn[:, local]
        norms = torch.linalg.vector_norm(diff.flatten(1), dim=1)
        values.append(norms)
        per_time.append(float(norms.mean()))
    stacked = torch.cat(values)
    return float(stacked.mean()), float(np.std(per_time))


def score_reconstruction(bank, gt, reco, prior, sino_dyn, cfg, phi, dphi_y, dphi_x):
    scores = _pair_scores(gt, reco)
    residual, residual_std = data_residual(bank, reco, sino_dyn, cfg.n_angles_dyn)
    diagnostics = sequence_diagnostics(phi, dphi_y, dphi_x, reco, prior)
    return {
        "tcr_last_psnr": scores["psnr_last"][0],
        "tcr_last_ssim": scores["ssim_last"][0],
        "tcr_all_psnr": scores["psnr_all"][0],
        "tcr_all_ssim": scores["ssim_all"][0],
        "nrmse": nrmse(gt, reco),
        "residual_tcr": residual,
        "residual_time_std": residual_std,
        **diagnostics,
    }


def reconstruct(mode, refine, pred, bank, split, cfg, alpha_init, alpha_dyn, phi, gamma_init, gamma_dyn, phi_norm_sq):
    landweber_frames = _as_torch(split["landweber"], bank.device)
    sino_init = _as_torch(split["sino_init"], bank.device)
    sino_dyn = _as_torch(split["sino_dyn"], bank.device)
    return reconstruct_weak_tcr(
        refine,
        pred,
        bank,
        landweber_frames,
        sino_init,
        sino_dyn,
        alpha_init,
        alpha_dyn,
        cfg.n_angles_init,
        cfg.n_angles_dyn,
        cfg.fista_iters,
        mode=mode,
        phi=phi,
        gamma_init=gamma_init,
        gamma_dyn=gamma_dyn,
        phi_norm_sq=phi_norm_sq,
    )


def select_hybrid_ratio(refine, pred, bank, val, cfg, ratio, grid, phi, phi_norm_sq):
    """Select alpha while gamma stays tied to that alpha: gamma = ratio * alpha."""
    gt = _as_torch(val["phantoms"], bank.device)
    best_init = None
    best_init_error = float("inf")
    for alpha in grid:
        gamma = ratio * float(alpha)
        reco, _ = reconstruct(
            "hybrid",
            refine,
            pred,
            bank,
            val,
            cfg,
            float(alpha),
            float(alpha),
            phi,
            gamma,
            gamma,
            phi_norm_sq,
        )
        error = _relative_l2(reco[:, :2], gt[:, :2])
        if error < best_init_error:
            best_init = float(alpha)
            best_init_error = error
    best_dyn = None
    best_dyn_error = float("inf")
    for alpha in grid:
        reco, _ = reconstruct(
            "hybrid",
            refine,
            pred,
            bank,
            val,
            cfg,
            best_init,
            float(alpha),
            phi,
            ratio * best_init,
            ratio * float(alpha),
            phi_norm_sq,
        )
        error = _relative_l2(reco, gt)
        if error < best_dyn_error:
            best_dyn = float(alpha)
            best_dyn_error = error
    return best_init, best_dyn, best_dyn_error


def select_hybrid(refine, pred, bank, val, cfg, gamma_init, gamma_dyn, grid, phi, phi_norm_sq):
    gt = _as_torch(val["phantoms"], bank.device)
    best_init = None
    best_init_error = float("inf")
    for alpha in grid:
        reco, _ = reconstruct(
            "hybrid",
            refine,
            pred,
            bank,
            val,
            cfg,
            float(alpha),
            float(alpha),
            phi,
            gamma_init,
            gamma_dyn,
            phi_norm_sq,
        )
        error = _relative_l2(reco[:, :2], gt[:, :2])
        if error < best_init_error:
            best_init = float(alpha)
            best_init_error = error
    best_dyn = None
    best_dyn_error = float("inf")
    for alpha in grid:
        reco, _ = reconstruct(
            "hybrid",
            refine,
            pred,
            bank,
            val,
            cfg,
            best_init,
            float(alpha),
            phi,
            gamma_init,
            gamma_dyn,
            phi_norm_sq,
        )
        error = _relative_l2(reco, gt)
        if error < best_dyn_error:
            best_dyn = float(alpha)
            best_dyn_error = error
    return best_init, best_dyn, best_dyn_error


def select_weak(refine, pred, bank, val, cfg, phi, phi_norm_sq):
    gt = _as_torch(val["phantoms"], bank.device)
    best = None
    best_error = float("inf")
    table = []
    for gamma in A1_GAMMAS:
        reco, _ = reconstruct(
            "weak",
            refine,
            pred,
            bank,
            val,
            cfg,
            0.0,
            0.0,
            phi,
            float(gamma),
            float(gamma),
            phi_norm_sq,
        )
        error = _relative_l2(reco, gt)
        table.append({"gamma": float(gamma), "val_relative_l2": error})
        print(f"    A1 gamma={gamma:.4g} val_relative_l2={error:.4f}", flush=True)
        if error < best_error:
            best = float(gamma)
            best_error = error
    return best, best_error, table


def mean_std(values):
    array = np.asarray(values, dtype=np.float64)
    std = float(array.std(ddof=1) if len(array) > 1 else 0.0)
    return float(array.mean()), std


def paired(base, other, key):
    left = np.asarray([row[key] for row in base], dtype=np.float64)
    right = np.asarray([row[key] for row in other], dtype=np.float64)
    delta = right - left
    mean, std = mean_std(delta)
    if np.allclose(delta, 0.0):
        wilcoxon_p = 1.0
        t_p = 1.0
    else:
        wilcoxon_p = float(stats.wilcoxon(right, left, zero_method="wilcox", alternative="two-sided").pvalue)
        t_p = float(stats.ttest_rel(right, left).pvalue)
    wins = int(np.sum(delta > 0))
    return mean, std, wilcoxon_p, t_p, wins


def write_report(rows_by_cell):
    lines = [
        "Weak-form regularizer ablation on encpatch, seeds 42-46.",
        "A0 is L1-TCR. A1 is pure weak causal consistency. A2 is L1 plus weak causal consistency.",
        "Weights are chosen on validation. Means and std are across seeds.",
        "",
    ]
    keys = (
        "tcr_last_psnr",
        "tcr_last_ssim",
        "tcr_all_psnr",
        "tcr_all_ssim",
        "nrmse",
        "residual_tcr",
        "weak_causal",
        "weak_dynamics",
        "fd_dynamics",
        "effective_rank",
        "temporal_smoothness",
    )
    for cell, rows in rows_by_cell.items():
        lines.append(cell)
        for key in keys:
            mean, std = mean_std([row[key] for row in rows])
            lines.append(f"  {key}: {mean:.4f} ± {std:.4f}")
        lines.append("")
    if "A0" in rows_by_cell:
        lines.append("Paired versus A0, last-frame scores and residual:")
        for cell, rows in rows_by_cell.items():
            if cell == "A0":
                continue
            for key, higher_better in (
                ("tcr_last_psnr", True),
                ("tcr_last_ssim", True),
                ("residual_tcr", False),
            ):
                mean, std, wilcoxon_p, t_p, wins = paired(rows_by_cell["A0"], rows, key)
                del higher_better
                lines.append(
                    f"  {cell} {key}: Δ {mean:+.4f} ± {std:.4f} "
                    f"Wilcoxon p={wilcoxon_p:.3f} t p={t_p:.3f} seeds_up={wins}/5"
                )
        lines.append("")
    text = "\n".join(lines) + "\n"
    (OUT / "weak_ablation.txt").write_text(text)
    return text


def main():
    cfg = Config()
    device = pick_device()
    print(f"device={device}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    bank = OperatorBank(cfg.img_size, cfg.n_det, device)
    phantoms, sino_init, landweber, sino_dyn = load_cache(ROOT / "data" / "small_tcr.npz", cfg)
    splits = split_data(phantoms, sino_init, landweber, sino_dyn, cfg)
    grid = np.logspace(-3, 0, 8)
    side = default_side(cfg.img_size)
    phi, dphi_y, dphi_x = gaussian_moments(
        cfg.img_size, n_side=side, sigma=2.0, device=device
    )
    phi_norm_sq = operator_norm_sq(phi)
    print(f"Gaussian moments M={phi.shape[0]} sigma=2 ||Phi||^2={phi_norm_sq:.4e}", flush=True)

    rows = {"A0": [], "A1": []}
    for ratio in RATIOS:
        rows[f"A2_r{ratio:g}"] = []
    for fraction in LIP_FRACTIONS:
        rows[f"A2L_f{fraction:g}"] = []
    selections = []
    from src.radon import equispaced_angles

    data_norm = bank.get(equispaced_angles(cfg.n_angles_init)).norm_sq
    print(f"||A*A||_init={data_norm:.4e}", flush=True)

    for seed in SEEDS:
        print(f"=== seed {seed} ===", flush=True)
        refine, pred, saved = load_models(seed, device)
        gt = _as_torch(splits["test"]["phantoms"], bank.device)
        sino_dyn_t = _as_torch(splits["test"]["sino_dyn"], bank.device)

        started = time.time()
        reco, prior = reconstruct(
            "l1",
            refine,
            pred,
            bank,
            splits["test"],
            cfg,
            saved["alpha_init"],
            saved["alpha_dyn"],
            phi,
            0.0,
            0.0,
            phi_norm_sq,
        )
        scored = score_reconstruction(
            bank, gt, reco, prior, sino_dyn_t, cfg, phi, dphi_y, dphi_x
        )
        scored["seed"] = seed
        scored["seconds"] = time.time() - started
        scored["alpha_init"] = saved["alpha_init"]
        scored["alpha_dyn"] = saved["alpha_dyn"]
        rows["A0"].append(scored)
        print(
            f"  A0 last {scored['tcr_last_psnr']:.2f}/{scored['tcr_last_ssim']:.3f} "
            f"residual {scored['residual_tcr']:.4f}",
            flush=True,
        )

        gamma, val_error, gamma_table = select_weak(
            refine, pred, bank, splits["val"], cfg, phi, phi_norm_sq
        )
        started = time.time()
        reco, prior = reconstruct(
            "weak",
            refine,
            pred,
            bank,
            splits["test"],
            cfg,
            0.0,
            0.0,
            phi,
            gamma,
            gamma,
            phi_norm_sq,
        )
        scored = score_reconstruction(
            bank, gt, reco, prior, sino_dyn_t, cfg, phi, dphi_y, dphi_x
        )
        scored["seed"] = seed
        scored["seconds"] = time.time() - started
        scored["gamma"] = gamma
        scored["val_relative_l2"] = val_error
        rows["A1"].append(scored)
        print(
            f"  A1 gamma={gamma:.4g} last {scored['tcr_last_psnr']:.2f}/{scored['tcr_last_ssim']:.3f} "
            f"residual {scored['residual_tcr']:.4f}",
            flush=True,
        )

        seed_select = {"seed": seed, "A1_gamma": gamma, "A1_table": gamma_table, "A2": [], "A2L": []}
        for ratio in RATIOS:
            print(f"  A2 ratio={ratio:g}: selecting alpha", flush=True)
            alpha_init, alpha_dyn, val_error = select_hybrid_ratio(
                refine, pred, bank, splits["val"], cfg, ratio, grid, phi, phi_norm_sq
            )
            started = time.time()
            reco, prior = reconstruct(
                "hybrid",
                refine,
                pred,
                bank,
                splits["test"],
                cfg,
                alpha_init,
                alpha_dyn,
                phi,
                ratio * alpha_init,
                ratio * alpha_dyn,
                phi_norm_sq,
            )
            scored = score_reconstruction(
                bank, gt, reco, prior, sino_dyn_t, cfg, phi, dphi_y, dphi_x
            )
            scored["seed"] = seed
            scored["seconds"] = time.time() - started
            scored["ratio"] = ratio
            scored["alpha_init"] = alpha_init
            scored["alpha_dyn"] = alpha_dyn
            scored["gamma_init"] = ratio * alpha_init
            scored["gamma_dyn"] = ratio * alpha_dyn
            scored["val_relative_l2"] = val_error
            rows[f"A2_r{ratio:g}"].append(scored)
            seed_select["A2"].append(
                {
                    "ratio": ratio,
                    "alpha_init": alpha_init,
                    "alpha_dyn": alpha_dyn,
                    "val_relative_l2": val_error,
                }
            )
            print(
                f"  A2 ratio={ratio:g} alpha={alpha_init:.4g}/{alpha_dyn:.4g} "
                f"last {scored['tcr_last_psnr']:.2f}/{scored['tcr_last_ssim']:.3f} "
                f"residual {scored['residual_tcr']:.4f}",
                flush=True,
            )
        for fraction in LIP_FRACTIONS:
            gamma = fraction * data_norm / phi_norm_sq
            print(f"  A2L fraction={fraction:g} gamma={gamma:.4g}: selecting alpha", flush=True)
            alpha_init, alpha_dyn, val_error = select_hybrid(
                refine,
                pred,
                bank,
                splits["val"],
                cfg,
                gamma,
                gamma,
                grid,
                phi,
                phi_norm_sq,
            )
            started = time.time()
            reco, prior = reconstruct(
                "hybrid",
                refine,
                pred,
                bank,
                splits["test"],
                cfg,
                alpha_init,
                alpha_dyn,
                phi,
                gamma,
                gamma,
                phi_norm_sq,
            )
            scored = score_reconstruction(
                bank, gt, reco, prior, sino_dyn_t, cfg, phi, dphi_y, dphi_x
            )
            scored["seed"] = seed
            scored["seconds"] = time.time() - started
            scored["fraction"] = fraction
            scored["alpha_init"] = alpha_init
            scored["alpha_dyn"] = alpha_dyn
            scored["gamma_init"] = gamma
            scored["gamma_dyn"] = gamma
            scored["val_relative_l2"] = val_error
            rows[f"A2L_f{fraction:g}"].append(scored)
            seed_select["A2L"].append(
                {
                    "fraction": fraction,
                    "gamma": gamma,
                    "alpha_init": alpha_init,
                    "alpha_dyn": alpha_dyn,
                    "val_relative_l2": val_error,
                }
            )
            print(
                f"  A2L fraction={fraction:g} alpha={alpha_init:.4g}/{alpha_dyn:.4g} "
                f"last {scored['tcr_last_psnr']:.2f}/{scored['tcr_last_ssim']:.3f} "
                f"residual {scored['residual_tcr']:.4f}",
                flush=True,
            )
        selections.append(seed_select)
        (OUT / "selections.json").write_text(json.dumps(selections, indent=2) + "\n")
        (OUT / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(write_report(rows), flush=True)

    # Choose the A2 ratio by mean validation error, then report that cell as A2.
    candidates = []
    for ratio in RATIOS:
        errors = [row["val_relative_l2"] for row in rows[f"A2_r{ratio:g}"]]
        candidates.append((float(np.mean(errors)), f"A2_r{ratio:g}"))
    for fraction in LIP_FRACTIONS:
        errors = [row["val_relative_l2"] for row in rows[f"A2L_f{fraction:g}"]]
        candidates.append((float(np.mean(errors)), f"A2L_f{fraction:g}"))
    candidates.sort()
    best_name = candidates[0][1]
    rows["A2"] = rows[best_name]
    print(f"A2 cell chosen by mean validation error: {best_name}", flush=True)
    (OUT / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(write_report(rows), flush=True)
    print(f"wrote {OUT / 'weak_ablation.txt'}", flush=True)


if __name__ == "__main__":
    main()
