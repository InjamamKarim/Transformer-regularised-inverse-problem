"""Compare the scaled paper transformer, MoE, and the deformable loop.

All three use the current trainer, including the solver-context schedule.
`transformer` is the small version of the official NextFramePredictorRefinement:
same encoder, RoPE transformer, and UNETR decoder, at width 128, 4 heads, and
3 layers. A backbone that already has a 20-epoch summary is reused.
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_small import Config, pick_device, split_data
from src.evaluate import evaluate_split, format_metrics, save_figure, select_alphas
from src.model import NextFramePredictor
from src.radon import OperatorBank, check_adjoint, equispaced_angles, interleaved_angles
from src.train import train_models

BACKBONES_TO_RUN = ("transformer", "moe", "stdeform")
# Colab T4, 20 epochs, prediction context was the refinement output only.
REFERENCE_MOE_LAST_PSNR = 22.56
REFERENCE_MOE_LAST_SSIM = 0.4207


def load_cache(path, cfg):
    n_total = cfg.n_train + cfg.n_val + cfg.n_test
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Generate it with scripts/run_small.py first.")
    with np.load(path) as blob:
        expected = (n_total, cfg.n_frames, cfg.img_size, cfg.img_size)
        if int(blob["seed"][0]) != cfg.seed or tuple(blob["phantoms"].shape) != expected:
            raise RuntimeError(f"{path} does not match seed {cfg.seed} and shape {expected}.")
        return (
            np.array(blob["phantoms"]),
            np.array(blob["sino_init"]),
            np.array(blob["landweber"]),
            np.array(blob["sino_dyn"]),
        )


def score_row(results):
    tcr = results["tcr"]
    rollout = results["rollout"]
    return {
        "tcr_last_psnr": tcr["psnr_last"][0],
        "tcr_last_psnr_std": tcr["psnr_last"][1],
        "tcr_last_ssim": tcr["ssim_last"][0],
        "tcr_last_ssim_std": tcr["ssim_last"][1],
        "tcr_all_psnr": tcr["psnr_all"][0],
        "tcr_all_ssim": tcr["ssim_all"][0],
        "rollout_last_psnr": rollout["psnr_last"][0],
        "rollout_last_ssim": rollout["ssim_last"][0],
        "residual_rollout": results["residual_rollout"],
        "residual_prior": results["residual_prior"],
        "residual_tcr": results["residual_tcr"],
    }


def saved_run(out_dir, epochs):
    summary_path = out_dir / "summary.json"
    if not summary_path.is_file():
        return None
    if not (out_dir / "refine.pt").is_file() or not (out_dir / "predict.pt").is_file():
        return None
    saved = json.loads(summary_path.read_text())
    if int(saved.get("epochs", -1)) != epochs or "scores" not in saved:
        return None
    return saved


def landweber_from_metrics(path):
    lines = path.read_text().splitlines()
    for index, line in enumerate(lines):
        if line.strip() == "Landweber":
            last = lines[index + 2]
            # "  last frame  PSNR 20.18 ± 1.29   SSIM 0.3351 ± 0.0892"
            parts = last.replace("±", " ").split()
            return float(parts[3]), float(parts[4]), float(parts[6]), float(parts[7])
    raise RuntimeError(f"No Landweber block in {path}")


def write_comparison(path, rows, landweber_last):
    lines = [
        "20-epoch comparison under the current trainer (solver-context schedule).",
        "transformer is the small-scale official architecture: width 128, 4 heads, 3 layers.",
        "All three were trained for 20 epochs, batch 4, seed 42, on the same small split.",
        "The earlier Colab MoE last frame 22.56 ± 1.36 dB / SSIM 0.4207 ± 0.0673",
        "is a reference only: that predictor was trained without Landweber context.",
        f"Landweber last frame: PSNR {landweber_last[0]:.2f} ± {landweber_last[1]:.2f}, "
        f"SSIM {landweber_last[2]:.4f} ± {landweber_last[3]:.4f}.",
        "",
        "backbone     params    rollout last PSNR/SSIM    L1-TCR last PSNR/SSIM     residual rollout/prior/L1-TCR",
    ]
    by_name = dict(rows)
    for name, row in rows:
        lines.append(
            f"{name:<12} {row['params']:<8} "
            f"{row['rollout_last_psnr']:.2f} / {row['rollout_last_ssim']:.3f}          "
            f"{row['tcr_last_psnr']:.2f} / {row['tcr_last_ssim']:.3f}             "
            f"{row['residual_rollout']:.2f} / {row['residual_prior']:.2f} / {row['residual_tcr']:.2f}"
        )
    ranked = sorted(rows, key=lambda item: (item[1]["tcr_last_ssim"], item[1]["tcr_last_psnr"]), reverse=True)
    best_name, best = ranked[0]
    lines.append("")
    lines.append(
        f"Highest last-frame L1-TCR SSIM on this split: {best_name} "
        f"({best['tcr_last_psnr']:.2f} dB / {best['tcr_last_ssim']:.3f})."
    )
    paper = by_name["transformer"]
    new = by_name["stdeform"]
    lines.append(
        f"stdeform vs scaled paper transformer: "
        f"PSNR {new['tcr_last_psnr']:.2f} vs {paper['tcr_last_psnr']:.2f}, "
        f"SSIM {new['tcr_last_ssim']:.3f} vs {paper['tcr_last_ssim']:.3f}."
    )
    lines.append(
        f"Reference only, unmatched Colab MoE: "
        f"{REFERENCE_MOE_LAST_PSNR:.2f} dB / {REFERENCE_MOE_LAST_SSIM:.3f}."
    )
    path.write_text("\n".join(lines) + "\n")
    return "\n".join(lines) + "\n"


def train_and_score(name, cfg, device, bank, splits, grid):
    out_dir = ROOT / "outputs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    model = NextFramePredictor(backbone=name)
    n_params = sum(parameter.numel() for parameter in model.parameters())
    del model
    print(f"{name}: {n_params} parameters, training for {cfg.epochs} epochs", flush=True)
    model_refine, model_pred, history = train_models(
        splits["train"]["phantoms"],
        splits["train"]["landweber"],
        device,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        backbone=name,
    )
    torch.save(model_refine.state_dict(), out_dir / "refine.pt")
    torch.save(model_pred.state_dict(), out_dir / "predict.pt")
    print(f"{name}: selecting regularization parameters", flush=True)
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
    print(f"{name}: alpha_init={alpha_init:.6f} alpha_dyn={alpha_dyn:.6f}", flush=True)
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
    text = f"backbone={name}\n" + text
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
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "backbone": name,
                "params": n_params,
                "epochs": cfg.epochs,
                "alpha_init": float(alpha_init),
                "alpha_dyn": float(alpha_dyn),
                "init_error": float(init_error),
                "dyn_error": float(dyn_error),
                "holds": bool(holds),
                "history": history,
                "scores": row,
            },
            indent=2,
        )
        + "\n"
    )
    print(text, flush=True)
    landweber_last = (
        results["landweber"]["psnr_last"][0],
        results["landweber"]["psnr_last"][1],
        results["landweber"]["ssim_last"][0],
        results["landweber"]["ssim_last"][1],
    )
    return row, landweber_last


def main():
    cfg = Config()
    device = pick_device()
    print(f"device={device}", flush=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    bank = OperatorBank(cfg.img_size, cfg.n_det, device)
    init_op = bank.get(equispaced_angles(cfg.n_angles_init))
    dyn_op = bank.get(interleaved_angles(2, cfg.n_angles_dyn, cfg.n_frames - 2))
    print(
        f"adjoint mismatch init={check_adjoint(init_op):.3e} dyn={check_adjoint(dyn_op):.3e} "
        f"||A*A|| init={init_op.norm_sq:.4f} dyn={dyn_op.norm_sq:.4f}",
        flush=True,
    )

    phantoms, sino_init, landweber, sino_dyn = load_cache(ROOT / "data" / "small_tcr.npz", cfg)
    splits = split_data(phantoms, sino_init, landweber, sino_dyn, cfg)
    grid = np.logspace(-3, 0, 8)
    rows = []
    landweber_last = None

    for name in BACKBONES_TO_RUN:
        out_dir = ROOT / "outputs" / name
        saved = saved_run(out_dir, cfg.epochs)
        if saved is not None:
            print(f"{name}: reusing the saved 20-epoch run", flush=True)
            rows.append((name, saved["scores"]))
            metrics_path = out_dir / "metrics.txt"
            if landweber_last is None and metrics_path.is_file():
                landweber_last = landweber_from_metrics(metrics_path)
            continue
        row, landweber_last = train_and_score(name, cfg, device, bank, splits, grid)
        rows.append((name, row))

    report = write_comparison(ROOT / "outputs" / "small_comparison.txt", rows, landweber_last)
    # Keep the earlier two-model file in step with the same scores.
    (ROOT / "outputs" / "stdeform_vs_moe.txt").write_text(report)
    print(report, flush=True)
    print(f"wrote {ROOT / 'outputs' / 'small_comparison.txt'}", flush=True)


if __name__ == "__main__":
    main()
