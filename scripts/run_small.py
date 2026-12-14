"""Generate the small dynamic-CT set, train TCR, and write the comparison."""

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backbones import BACKBONES
from src.evaluate import evaluate_split, format_metrics, save_figure, select_alphas
from src.phantoms import generate_sequences
from src.radon import OperatorBank, check_adjoint, equispaced_angles, interleaved_angles
from src.reconstruct import landweber
from src.train import train_models


@dataclass(frozen=True)
class Config:
    img_size: int = 32
    n_frames: int = 6
    n_det: int = 64
    n_train: int = 200
    n_val: int = 10
    n_test: int = 20
    n_angles_init: int = 12
    n_angles_dyn: int = 3
    noise_level: float = 0.05
    batch_size: int = 4
    epochs: int = 20
    landweber_iters: int = 19
    fista_iters: int = 80
    seed: int = 42


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def add_noise(sinogram, level, generator):
    peak = sinogram.abs().amax(dim=(-1, -2), keepdim=True)
    noise = torch.randn(sinogram.shape, generator=generator, dtype=torch.float32)
    return sinogram + noise.to(sinogram.device) * level * peak


def measure(phantoms, bank, cfg, generator):
    images = torch.from_numpy(phantoms).to(bank.device)
    n_seq, n_frames, _, _ = images.shape
    op_init = bank.get(equispaced_angles(cfg.n_angles_init))
    sino_init = []
    for time in range(2):
        sino_init.append(add_noise(op_init.forward(images[:, time]), cfg.noise_level, generator))
    sino_init = torch.stack(sino_init, dim=1)
    flat = sino_init.reshape(n_seq * 2, cfg.n_angles_init, cfg.n_det)
    initial = landweber(op_init, flat, cfg.landweber_iters).reshape(n_seq, 2, cfg.img_size, cfg.img_size)
    sino_dyn = []
    n_dynamic = n_frames - 2
    for time in range(2, n_frames):
        op = bank.get(interleaved_angles(time, cfg.n_angles_dyn, n_dynamic))
        sino_dyn.append(add_noise(op.forward(images[:, time]), cfg.noise_level, generator))
    sino_dyn = torch.stack(sino_dyn, dim=1)
    return sino_init.cpu().numpy(), initial.cpu().numpy(), sino_dyn.cpu().numpy()


def split_data(phantoms, sino_init, initial, sino_dyn, cfg):
    bounds = np.cumsum([0, cfg.n_train, cfg.n_val, cfg.n_test])
    names = ("train", "val", "test")
    splits = {}
    for name, start, stop in zip(names, bounds[:-1], bounds[1:]):
        splits[name] = {
            "phantoms": phantoms[start:stop],
            "sino_init": sino_init[start:stop],
            "landweber": initial[start:stop],
            "sino_dyn": sino_dyn[start:stop],
        }
    return splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="transformer", choices=BACKBONES)
    args = parser.parse_args()
    cfg = Config()
    device = pick_device()
    print(f"backbone={args.backbone}", flush=True)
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

    n_total = cfg.n_train + cfg.n_val + cfg.n_test
    print(f"generating {n_total} sequences", flush=True)
    phantoms = generate_sequences(n_total, cfg.img_size, cfg.n_frames, random.Random(cfg.seed))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(cfg.seed)
    with torch.no_grad():
        sino_init, initial, sino_dyn = measure(phantoms, bank, cfg, generator)
    splits = split_data(phantoms, sino_init, initial, sino_dyn, cfg)

    data_dir = ROOT / "data"
    out_dir = ROOT / "outputs" / args.backbone
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        data_dir / "small_tcr.npz",
        phantoms=phantoms,
        sino_init=sino_init,
        landweber=initial,
        sino_dyn=sino_dyn,
        seed=np.array([cfg.seed]),
    )

    print("training", flush=True)
    model_refine, model_pred, history = train_models(
        splits["train"]["phantoms"],
        splits["train"]["landweber"],
        device,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        seed=cfg.seed,
        backbone=args.backbone,
    )
    torch.save(model_refine.state_dict(), out_dir / "refine.pt")
    torch.save(model_pred.state_dict(), out_dir / "predict.pt")

    # Eight log-spaced penalties. The public code searches about 1e-1 to 1e1.7
    # in its own operator units; this grid covers the scale of the projector here.
    grid = np.logspace(-3, 0, 8)
    print("selecting regularization parameters", flush=True)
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
    print(f"chosen alpha_init={alpha_init:.4f} alpha_dyn={alpha_dyn:.4f}", flush=True)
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
    text = f"backbone={args.backbone}\n" + text
    (out_dir / "metrics.txt").write_text(text)
    save_figure(results["images"], out_dir / "last_frame_comparison.png")
    print(text, flush=True)
    print(f"wrote {out_dir / 'metrics.txt'}", flush=True)
    print(f"wrote {out_dir / 'last_frame_comparison.png'}", flush=True)
    if not holds:
        print("The last-frame comparison did not favor L1-TCR on both metrics.", flush=True)


if __name__ == "__main__":
    main()
