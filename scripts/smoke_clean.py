"""Shape, checkpoint, and causality checks for the clean ablation variants."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import NextFramePredictor

NAMES = (
    "hashdec2",
    "enc2d",
    "encpatch",
    "enc2d1d",
    "hash_l3",
    "hash_l5",
    "hash_t14",
    "hash_w256",
    "hash_b2",
    "hash_b8",
    "hash_p2",
    "def_spatial",
    "def_st",
)


def n_params(model):
    return sum(parameter.numel() for parameter in model.parameters())


def check_shape(name):
    model = NextFramePredictor(backbone=name).eval()
    frames = torch.randn(2, 6, 1, 32, 32)
    with torch.no_grad():
        out = model(frames)
    if tuple(out.shape) != (2, 7, 1, 32, 32):
        raise RuntimeError(f"{name} returned {tuple(out.shape)}")
    if not torch.isfinite(out).all():
        raise RuntimeError(f"{name} produced a non-finite value")
    return n_params(model)


def check_causality(name):
    model = NextFramePredictor(backbone=name).eval()
    frames = torch.randn(1, 4, 1, 32, 32)
    perturbed = frames.clone()
    perturbed[:, -1] = torch.randn_like(perturbed[:, -1])
    with torch.no_grad():
        base = model(frames)
        changed = model(perturbed)
    # Perturbing the last input may change that frame's output and the future slot.
    # Earlier outputs must stay put.
    leak = (base[:, :-2] - changed[:, :-2]).abs().max().item()
    return leak


def check_hashdec2_checkpoint():
    path = ROOT / "outputs" / "hashdec2" / "predict.pt"
    if not path.is_file():
        print("hashdec2 checkpoint missing, skip load", flush=True)
        return
    model = NextFramePredictor(backbone="hashdec2")
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 1, 32, 32))
    if tuple(out.shape) != (1, 4, 1, 32, 32):
        raise RuntimeError("hashdec2 checkpoint no longer matches the model")
    print("hashdec2 checkpoint loads", flush=True)


def main():
    check_hashdec2_checkpoint()
    for name in NAMES:
        params = check_shape(name)
        leak = check_causality(name)
        print(f"{name}: params={params} leak={leak:.3e}", flush=True)
        if name in ("enc2d", "encpatch", "enc2d1d") and leak > 1e-5:
            raise RuntimeError(f"{name} leaked future information: {leak}")


if __name__ == "__main__":
    main()
