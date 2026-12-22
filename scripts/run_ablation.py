"""Ablate the architecture ideas on the same small split as the paper transformer.

Each new backbone is trained for 20 epochs with the current trainer. Saved
20-epoch runs are reused. The scaled paper transformer is the score to beat.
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

from scripts.compare_stdeform import (
    landweber_from_metrics,
    load_cache,
    saved_run,
    score_row,
    train_and_score,
)
from scripts.run_small import Config, pick_device, split_data
from src.radon import OperatorBank, check_adjoint, equispaced_angles, interleaved_angles

# Baselines already trained, then one change at a time.
ABLATIONS = (
    ("transformer", "scaled paper transformer"),
    ("stdeform", "Ideas 2+3+4+5, hash decoder"),
    ("hashdec", "Idea 5 only: paper transformer, hash decoder"),
    ("st_unetr", "Ideas 2+3+4, UNETR decoder"),
    ("st_conv", "Ideas 2+3+4, small conv decoder"),
    ("st_noexpert", "Ideas 2+3+5, one feed-forward map"),
    ("st_noloop", "Ideas 2+4+5, one pass"),
    ("hashdec2", "Idea 5, two transformer layers"),
    ("hashdec1", "Idea 5, one transformer layer"),
    ("loophash", "Ideas 3+5: looped transformer, hash decoder"),
)


def write_report(path, rows, landweber_last):
    lines = [
        "Ablation on the small split, 20 epochs, batch 4, seed 42, current trainer.",
        "transformer is the scaled paper architecture. Higher PSNR and SSIM are better.",
        f"Landweber last frame: PSNR {landweber_last[0]:.2f} ± {landweber_last[1]:.2f}, "
        f"SSIM {landweber_last[2]:.4f} ± {landweber_last[3]:.4f}.",
        "",
        "backbone      params    L1-TCR last PSNR/SSIM    all-frame PSNR/SSIM    rollout last PSNR/SSIM",
    ]
    paper = None
    for name, label, row in rows:
        lines.append(
            f"{name:<12} {row['params']:<8} "
            f"{row['tcr_last_psnr']:.2f} / {row['tcr_last_ssim']:.3f}             "
            f"{row['tcr_all_psnr']:.2f} / {row['tcr_all_ssim']:.3f}            "
            f"{row['rollout_last_psnr']:.2f} / {row['rollout_last_ssim']:.3f}"
        )
        lines.append(f"             {label}")
        if name == "transformer":
            paper = row
    lines.append("")
    if paper is not None:
        lines.append("Change versus the scaled paper transformer, last-frame L1-TCR:")
        for name, label, row in rows:
            if name == "transformer":
                continue
            d_psnr = row["tcr_last_psnr"] - paper["tcr_last_psnr"]
            d_ssim = row["tcr_last_ssim"] - paper["tcr_last_ssim"]
            lines.append(
                f"  {name:<12} PSNR {d_psnr:+.2f} dB   SSIM {d_ssim:+.3f}   "
                f"params {row['params'] / paper['params']:.2f}x"
            )
    path.write_text("\n".join(lines) + "\n")
    return "\n".join(lines) + "\n"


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
        f"adjoint mismatch init={check_adjoint(init_op):.3e} dyn={check_adjoint(dyn_op):.3e}",
        flush=True,
    )
    phantoms, sino_init, landweber, sino_dyn = load_cache(ROOT / "data" / "small_tcr.npz", cfg)
    splits = split_data(phantoms, sino_init, landweber, sino_dyn, cfg)
    grid = np.logspace(-3, 0, 8)

    rows = []
    landweber_last = landweber_from_metrics(ROOT / "outputs" / "transformer" / "metrics.txt")
    for name, label in ABLATIONS:
        out_dir = ROOT / "outputs" / name
        saved = saved_run(out_dir, cfg.epochs)
        if saved is not None:
            print(f"{name}: reusing the saved 20-epoch run", flush=True)
            rows.append((name, label, saved["scores"]))
            continue
        row, landweber_last = train_and_score(name, cfg, device, bank, splits, grid)
        rows.append((name, label, row))

    report = write_report(ROOT / "outputs" / "ablation.txt", rows, landweber_last)
    print(report, flush=True)
    print(f"wrote {ROOT / 'outputs' / 'ablation.txt'}", flush=True)


if __name__ == "__main__":
    main()
