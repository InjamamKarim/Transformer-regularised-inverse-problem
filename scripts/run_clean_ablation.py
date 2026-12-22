"""Priority clean ablation: 5-seed baselines, hash tuning, encoder, deformable.

Each configuration is trained for 20 epochs with the current trainer. Alpha is
chosen on validation from logspace(-3, 0, 8). Seed 42 of transformer and
hashdec2 reuses the saved runs. Later phases reuse hashdec2 seeds from Phase 0.
"""

import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare_stdeform import landweber_from_metrics, load_cache, score_row
from scripts.run_small import Config, pick_device, split_data
from src.evaluate import evaluate_split, format_metrics, save_figure, select_alphas
from src.model import NextFramePredictor
from src.radon import OperatorBank, check_adjoint, equispaced_angles, interleaved_angles
from src.train import train_models

SEEDS = (42, 43, 44, 45, 46)
CLEAN_ROOT = ROOT / "outputs" / "clean"
REUSE_SEED42 = {
    "transformer": ROOT / "outputs" / "transformer",
    "hashdec2": ROOT / "outputs" / "hashdec2",
}

PHASE0 = (
    ("transformer", "scaled paper transformer"),
    ("hashdec2", "2-layer transformer, hash decoder"),
)
PHASE10 = (
    ("hashdec2", "default hash: 4 levels, base 4, table 2^12, MLP 128, patch 4"),
    ("hash_l3", "hash levels 3"),
    ("hash_l5", "hash levels 5"),
    ("hash_t14", "hash table 2^14"),
    ("hash_w256", "hash MLP width 256"),
    ("hash_b2", "hash base resolution 2"),
    ("hash_b8", "hash base resolution 8"),
    ("hash_p2", "patch size 2"),
)
PHASE3 = (
    ("hashdec2", "3D CNN encoder"),
    ("enc2d", "per-frame 2D CNN"),
    ("encpatch", "patch embedding only"),
    ("enc2d1d", "2D CNN plus causal 1D time mix"),
)
PHASE6 = (
    ("hashdec2", "standard temporal self-attention"),
    ("def_spatial", "spatial-only deformable plus 2-layer transformer"),
    ("def_st", "2 untied spatio-temporal deformable layers"),
)


def seed_dir(name, seed):
    return CLEAN_ROOT / name / f"seed_{seed}"


def saved_seed(name, seed, epochs):
    path = seed_dir(name, seed) / "summary.json"
    if not path.is_file():
        return None
    saved = json.loads(path.read_text())
    if int(saved.get("epochs", -1)) != epochs or "scores" not in saved:
        return None
    if int(saved.get("seed", -1)) != seed:
        return None
    return saved


def reuse_seed42(name, epochs):
    source = REUSE_SEED42.get(name)
    if source is None:
        return None
    summary_path = source / "summary.json"
    if not summary_path.is_file():
        return None
    saved = json.loads(summary_path.read_text())
    if int(saved.get("epochs", -1)) != epochs or "scores" not in saved:
        return None
    dest = seed_dir(name, 42)
    dest.mkdir(parents=True, exist_ok=True)
    payload = dict(saved)
    payload["seed"] = 42
    payload["reused_from"] = str(source.relative_to(ROOT))
    (dest / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    metrics = source / "metrics.txt"
    if metrics.is_file():
        shutil.copy2(metrics, dest / "metrics.txt")
    return payload


def train_and_score_seed(name, seed, cfg, device, bank, splits, grid):
    out_dir = seed_dir(name, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = NextFramePredictor(backbone=name)
    n_params = sum(parameter.numel() for parameter in model.parameters())
    del model
    print(f"{name} seed={seed}: {n_params} parameters, training for {cfg.epochs} epochs", flush=True)
    model_refine, model_pred, history = train_models(
        splits["train"]["phantoms"],
        splits["train"]["landweber"],
        device,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        seed=seed,
        backbone=name,
    )
    torch.save(model_refine.state_dict(), out_dir / "refine.pt")
    torch.save(model_pred.state_dict(), out_dir / "predict.pt")
    print(f"{name} seed={seed}: selecting regularization parameters", flush=True)
    alpha_init, alpha_dyn, init_error, dyn_error = select_alphas(
        model_refine,
        model_pred,
        bank,
        splits["val"],
        cfg.n_angles_init,
        cfg.n_angles_dyn,
        cfg.fista_iters,
        grid,
    )
    print(
        f"{name} seed={seed}: alpha_init={alpha_init:.6f} alpha_dyn={alpha_dyn:.6f}",
        flush=True,
    )
    results = evaluate_split(
        model_refine,
        model_pred,
        bank,
        splits["test"],
        alpha_init,
        alpha_dyn,
        cfg.n_angles_init,
        cfg.n_angles_dyn,
        cfg.fista_iters,
        cfg.landweber_iters,
    )
    text, holds = format_metrics(alpha_init, alpha_dyn, init_error, dyn_error, results, history)
    text = f"backbone={name}\nseed={seed}\n" + text
    (out_dir / "metrics.txt").write_text(text)
    save_figure(results["images"], out_dir / "last_frame_comparison.png")
    np.savez_compressed(
        out_dir / "test_images.npz",
        gt=results["images"]["gt"],
        tcr=results["images"]["tcr"],
        prior=results["images"]["prior"],
        rollout=results["images"]["rollout"],
    )
    row = score_row(results)
    row["params"] = n_params
    row["alpha_init"] = float(alpha_init)
    row["alpha_dyn"] = float(alpha_dyn)
    row["holds"] = bool(holds)
    payload = {
        "backbone": name,
        "seed": seed,
        "params": n_params,
        "epochs": cfg.epochs,
        "alpha_init": float(alpha_init),
        "alpha_dyn": float(alpha_dyn),
        "init_error": float(init_error),
        "dyn_error": float(dyn_error),
        "holds": bool(holds),
        "history": history,
        "scores": row,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(text, flush=True)
    return payload


def ensure_run(name, seed, cfg, device, bank, splits, grid):
    saved = saved_seed(name, seed, cfg.epochs)
    if saved is not None:
        print(f"{name} seed={seed}: reusing saved clean run", flush=True)
        return saved
    if seed == 42:
        reused = reuse_seed42(name, cfg.epochs)
        if reused is not None:
            print(f"{name} seed=42: reusing the earlier 20-epoch run", flush=True)
            return reused
    return train_and_score_seed(name, seed, cfg, device, bank, splits, grid)


def collect(name, cfg):
    rows = []
    for seed in SEEDS:
        saved = saved_seed(name, seed, cfg.epochs)
        if saved is None:
            raise RuntimeError(f"Missing {name} seed {seed}")
        rows.append(saved)
    return rows


def mean_std(values):
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=1) if len(array) > 1 else 0.0)


def paired_report(left, right, key):
    a = np.asarray([row["scores"][key] for row in left], dtype=np.float64)
    b = np.asarray([row["scores"][key] for row in right], dtype=np.float64)
    delta = b - a
    mean, std = mean_std(delta)
    if np.allclose(delta, 0.0):
        wilcoxon_p = 1.0
        t_p = 1.0
    else:
        wilcoxon_p = float(stats.wilcoxon(b, a, zero_method="wilcox", alternative="two-sided").pvalue)
        t_p = float(stats.ttest_rel(b, a).pvalue)
    return {
        "delta_mean": mean,
        "delta_std": std,
        "wilcoxon_p": wilcoxon_p,
        "ttest_p": t_p,
    }


def summarize_model(name, label, runs):
    scores = [run["scores"] for run in runs]
    summary = {
        "name": name,
        "label": label,
        "params": runs[0]["params"],
        "n_seeds": len(runs),
        "alphas": [
            {"seed": run["seed"], "alpha_init": run["alpha_init"], "alpha_dyn": run["alpha_dyn"]}
            for run in runs
        ],
    }
    for key in (
        "tcr_last_psnr",
        "tcr_last_ssim",
        "tcr_all_psnr",
        "tcr_all_ssim",
        "rollout_last_psnr",
        "rollout_last_ssim",
        "residual_prior",
        "residual_tcr",
    ):
        mean, std = mean_std([row[key] for row in scores])
        summary[key] = mean
        summary[key + "_std"] = std
    return summary


def format_phase(title, summaries, baseline_name, runs_by_name):
    lines = [title, ""]
    lines.append(
        "model        params    last PSNR mean±std     last SSIM mean±std     "
        "rollout SSIM mean±std    prior residual"
    )
    for item in summaries:
        lines.append(
            f"{item['name']:<12} {item['params']:<8} "
            f"{item['tcr_last_psnr']:.2f} ± {item['tcr_last_psnr_std']:.2f}          "
            f"{item['tcr_last_ssim']:.3f} ± {item['tcr_last_ssim_std']:.3f}         "
            f"{item['rollout_last_ssim']:.3f} ± {item['rollout_last_ssim_std']:.3f}        "
            f"{item['residual_prior']:.2f}"
        )
        lines.append(f"             {item['label']}")
        alpha_bits = ", ".join(
            f"{entry['seed']}:{entry['alpha_init']:.4g}/{entry['alpha_dyn']:.4g}"
            for entry in item["alphas"]
        )
        lines.append(f"             alpha_init/alpha_dyn by seed: {alpha_bits}")
    if baseline_name in runs_by_name:
        lines.append("")
        lines.append(f"Paired comparison versus {baseline_name} across seeds:")
        base_runs = runs_by_name[baseline_name]
        for item in summaries:
            if item["name"] == baseline_name:
                continue
            other = runs_by_name[item["name"]]
            psnr = paired_report(base_runs, other, "tcr_last_psnr")
            ssim = paired_report(base_runs, other, "tcr_last_ssim")
            lines.append(
                f"  {item['name']}: PSNR Δ {psnr['delta_mean']:+.2f} ± {psnr['delta_std']:.2f} "
                f"(Wilcoxon p={psnr['wilcoxon_p']:.3f}, t p={psnr['ttest_p']:.3f}); "
                f"SSIM Δ {ssim['delta_mean']:+.3f} ± {ssim['delta_std']:.3f} "
                f"(Wilcoxon p={ssim['wilcoxon_p']:.3f}, t p={ssim['ttest_p']:.3f})"
            )
    lines.append("")
    return lines


def write_tables(cfg, landweber_last, phases):
    lines = [
        "Clean ablation on the small split.",
        "20 epochs, batch 4, seeds 42-46, current trainer.",
        "Alpha is chosen per run on validation from logspace(-3, 0, 8).",
        "Means and standard deviations are across seeds. Higher PSNR and SSIM are better.",
        f"Landweber last frame: PSNR {landweber_last[0]:.2f} ± {landweber_last[1]:.2f}, "
        f"SSIM {landweber_last[2]:.4f} ± {landweber_last[3]:.4f}.",
        "",
    ]
    payload = {"seeds": list(SEEDS), "phases": {}}
    for title, models, baseline in phases:
        summaries = []
        runs_by_name = {}
        complete = True
        for name, label in models:
            try:
                runs = collect(name, cfg)
            except RuntimeError:
                complete = False
                break
            runs_by_name[name] = runs
            summaries.append(summarize_model(name, label, runs))
        if not complete:
            continue
        lines.extend(format_phase(title, summaries, baseline, runs_by_name))
        payload["phases"][title] = summaries
    text = "\n".join(lines) + "\n"
    (ROOT / "outputs" / "clean_ablation.txt").write_text(text)
    (CLEAN_ROOT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    return text


def run_phase(models, cfg, device, bank, splits, grid):
    for name, _label in models:
        for seed in SEEDS:
            ensure_run(name, seed, cfg, device, bank, splits, grid)


def main():
    cfg = Config()
    device = pick_device()
    print(f"device={device}", flush=True)
    bank = OperatorBank(cfg.img_size, cfg.n_det, device)
    init_op = bank.get(equispaced_angles(cfg.n_angles_init))
    dyn_op = bank.get(interleaved_angles(2, cfg.n_angles_dyn, cfg.n_frames - 2))
    print(
        f"adjoint mismatch init={check_adjoint(init_op):.3e} dyn={check_adjoint(dyn_op):.3e}",
        flush=True,
    )
    phantoms, sino_init, landweber, sino_dyn = load_cache(ROOT / "data" / "small_tcr.npz", cfg)
    splits = split_data(phantoms, sino_init, landweber, sino_dyn, cfg)
    grid = np.logspace(-3, 0, 8)
    landweber_last = landweber_from_metrics(ROOT / "outputs" / "transformer" / "metrics.txt")
    CLEAN_ROOT.mkdir(parents=True, exist_ok=True)

    phases = (
        ("Phase 0: 5-seed baseline", PHASE0, "transformer"),
        ("Phase 10: hash decoder hyperparameters", PHASE10, "hashdec2"),
        ("Phase 3: encoder ablation", PHASE3, "hashdec2"),
        ("Phase 6: clean deformable ablation", PHASE6, "hashdec2"),
    )
    for title, models, _baseline in phases:
        print(f"=== {title} ===", flush=True)
        run_phase(models, cfg, device, bank, splits, grid)
        text = write_tables(cfg, landweber_last, phases)
        print(text, flush=True)

    print(f"wrote {ROOT / 'outputs' / 'clean_ablation.txt'}", flush=True)


if __name__ == "__main__":
    main()
