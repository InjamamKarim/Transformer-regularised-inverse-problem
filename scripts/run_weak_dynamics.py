"""A3 and A5: weak dynamics on top of the encpatch L1-TCR solve.

Velocity is estimated from the previous reconstruction and the current prior,
then frozen for that frame. Alpha stays at the saved A0 value so the test
isolates the dynamics weight. Beta is set from the same Lipschitz fractions
used for the causal weak term.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare_stdeform import load_cache
from scripts.run_small import Config, pick_device, split_data
from scripts.run_weak_ablation import load_models, mean_std, score_reconstruction
from src.evaluate import _as_torch, reconstruct_l1_tcr
from src.radon import OperatorBank, equispaced_angles, interleaved_angles
from src.reconstruct import fista
from src.weak import (
    default_side,
    dynamics_target,
    estimate_velocity,
    gaussian_moments,
    operator_norm_sq,
)

SEEDS = (42, 43, 44, 45, 46)
FRACTIONS = (0.01, 0.1, 1.0)
OUT = ROOT / "outputs" / "weak"


@torch.no_grad()
def reconstruct_dynamics(
    refine,
    pred,
    bank,
    split,
    cfg,
    alpha_init,
    alpha_dyn,
    phi,
    dphi_y,
    dphi_x,
    phi_norm_sq,
    beta,
    gamma,
    ridge,
):
    landweber_frames = _as_torch(split["landweber"], bank.device)
    sino_init = _as_torch(split["sino_init"], bank.device)
    sino_dyn = _as_torch(split["sino_dyn"], bank.device)
    n_frames = sino_dyn.shape[1] + 2
    refined = refine(landweber_frames.unsqueeze(2))
    op_init = bank.get(equispaced_angles(cfg.n_angles_init))
    recs = []
    priors = []
    for time in range(2):
        prior = refined[:, time, 0]
        priors.append(prior)
        previous = recs[-1] if recs else None
        target = None
        use_beta = 0.0
        if previous is not None and beta > 0:
            velocity_y, velocity_x = estimate_velocity(
                phi, dphi_y, dphi_x, prior, previous, ridge=ridge
            )
            target = dynamics_target(phi, dphi_y, dphi_x, previous, velocity_y, velocity_x)
            use_beta = beta
        recs.append(
            fista(
                op_init,
                sino_init[:, time],
                prior,
                alpha_init,
                cfg.fista_iters,
                phi=phi,
                gamma=gamma,
                phi_norm_sq=phi_norm_sq,
                beta=use_beta,
                moment_target=target,
            )
        )
    n_dynamic = n_frames - 2
    for time in range(2, n_frames):
        context = torch.stack(recs, dim=1).unsqueeze(2)
        prior = pred(context)[:, -1, 0]
        priors.append(prior)
        previous = recs[-1]
        velocity_y, velocity_x = estimate_velocity(
            phi, dphi_y, dphi_x, prior, previous, ridge=ridge
        )
        target = dynamics_target(phi, dphi_y, dphi_x, previous, velocity_y, velocity_x)
        op = bank.get(interleaved_angles(time, cfg.n_angles_dyn, n_dynamic))
        recs.append(
            fista(
                op,
                sino_dyn[:, time - 2],
                prior,
                alpha_dyn,
                cfg.fista_iters,
                phi=phi,
                gamma=gamma,
                phi_norm_sq=phi_norm_sq,
                beta=beta,
                moment_target=target,
            )
        )
    return torch.stack(recs, dim=1), torch.stack(priors, dim=1)


def main():
    cfg = Config()
    device = pick_device()
    print(f"device={device}", flush=True)
    bank = OperatorBank(cfg.img_size, cfg.n_det, device)
    phantoms, sino_init, landweber, sino_dyn = load_cache(ROOT / "data" / "small_tcr.npz", cfg)
    splits = split_data(phantoms, sino_init, landweber, sino_dyn, cfg)
    side = default_side(cfg.img_size)
    phi, dphi_y, dphi_x = gaussian_moments(cfg.img_size, n_side=side, sigma=2.0, device=device)
    phi_norm_sq = operator_norm_sq(phi)
    data_norm = bank.get(equispaced_angles(cfg.n_angles_init)).norm_sq
    gamma_safe = 0.01 * data_norm / phi_norm_sq
    rows = {}
    for fraction in FRACTIONS:
        rows[f"A3_f{fraction:g}"] = []
        rows[f"A5_f{fraction:g}"] = []
    rows["A4"] = []

    for seed in SEEDS:
        print(f"=== seed {seed} ===", flush=True)
        refine, pred, saved = load_models(seed, device)
        gt = _as_torch(splits["test"]["phantoms"], bank.device)
        sino_dyn_t = _as_torch(splits["test"]["sino_dyn"], bank.device)
        for fraction in FRACTIONS:
            beta = fraction * data_norm / phi_norm_sq
            for name, gamma, ridge in (
                (f"A3_f{fraction:g}", 0.0, 1e-3),
                (f"A5_f{fraction:g}", gamma_safe, 1e-2),
            ):
                reco, prior = reconstruct_dynamics(
                    refine,
                    pred,
                    bank,
                    splits["test"],
                    cfg,
                    saved["alpha_init"],
                    saved["alpha_dyn"],
                    phi,
                    dphi_y,
                    dphi_x,
                    phi_norm_sq,
                    beta,
                    gamma,
                    ridge,
                )
                scored = score_reconstruction(
                    bank, gt, reco, prior, sino_dyn_t, cfg, phi, dphi_y, dphi_x
                )
                scored["seed"] = seed
                scored["beta"] = beta
                scored["gamma"] = gamma
                rows[name].append(scored)
                print(
                    f"  {name} last {scored['tcr_last_psnr']:.2f}/{scored['tcr_last_ssim']:.3f} "
                    f"residual {scored['residual_tcr']:.4f} weak_dyn {scored['weak_dynamics']:.4f}",
                    flush=True,
                )
        # A4: weak field ridge on the velocity diagnostic only. The image solve stays A0.
        reco, prior = reconstruct_l1_tcr(
            refine,
            pred,
            bank,
            _as_torch(splits["test"]["landweber"], bank.device),
            _as_torch(splits["test"]["sino_init"], bank.device),
            sino_dyn_t,
            saved["alpha_init"],
            saved["alpha_dyn"],
            cfg.n_angles_init,
            cfg.n_angles_dyn,
            cfg.fista_iters,
        )
        scored = score_reconstruction(bank, gt, reco, prior, sino_dyn_t, cfg, phi, dphi_y, dphi_x)
        scored["seed"] = seed
        rows["A4"].append(scored)
        print(
            f"  A4 image solve is A0: last {scored['tcr_last_psnr']:.2f}/{scored['tcr_last_ssim']:.3f}",
            flush=True,
        )

    lines = ["Weak dynamics ablation on encpatch, seeds 42-46.", ""]
    for name, cell in rows.items():
        lines.append(name)
        for key in (
            "tcr_last_psnr",
            "tcr_last_ssim",
            "nrmse",
            "residual_tcr",
            "weak_dynamics",
            "fd_dynamics",
            "effective_rank",
        ):
            mean, std = mean_std([row[key] for row in cell])
            lines.append(f"  {key}: {mean:.4f} ± {std:.4f}")
        lines.append("")
    text = "\n".join(lines) + "\n"
    (OUT / "weak_dynamics.txt").write_text(text)
    (OUT / "dynamics_rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
