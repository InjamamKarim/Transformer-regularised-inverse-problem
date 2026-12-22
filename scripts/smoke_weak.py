"""Shape and consistency checks for the weak-form TCR solve."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.radon import OperatorBank, equispaced_angles
from src.reconstruct import fista, weak_quadratic
from src.weak import apply_moments, default_side, gaussian_moments, operator_norm_sq


def main():
    device = torch.device("cpu")
    side = default_side(32)
    phi, dphi_y, dphi_x = gaussian_moments(32, n_side=side, sigma=2.0, device=device)
    print(f"M={phi.shape[0]} side={side} ||Phi||^2={operator_norm_sq(phi):.4e}", flush=True)
    mass = phi.flatten(1).sum(dim=1)
    if not torch.allclose(mass, torch.ones_like(mass), atol=1e-5):
        raise RuntimeError("Test functions are not L1-normalized.")
    image = torch.rand(2, 32, 32)
    moments = apply_moments(phi, image)
    if tuple(moments.shape) != (2, phi.shape[0]):
        raise RuntimeError(f"Moment shape {tuple(moments.shape)}")
    if dphi_y.shape != phi.shape or dphi_x.shape != phi.shape:
        raise RuntimeError("Gradient test functions have the wrong shape.")

    bank = OperatorBank(32, 64, device)
    op = bank.get(equispaced_angles(12))
    print(f"||A*A||={op.norm_sq:.4e}", flush=True)
    measurement = op.forward(image)
    prior = image * 0.8
    base = fista(op, measurement, prior, 0.007, max_iter=8)
    same = fista(op, measurement, prior, 0.007, max_iter=8, phi=phi, gamma=0.0)
    gap = float((base - same).abs().max())
    print(f"gamma=0 matches plain FISTA: max gap {gap:.3e}", flush=True)
    if gap > 1e-6:
        raise RuntimeError("Weak FISTA with gamma=0 changed the baseline solve.")
    hybrid = fista(op, measurement, prior, 0.007, max_iter=8, phi=phi, gamma=0.1)
    weak = weak_quadratic(op, measurement, prior, phi, gamma=0.1, max_iter=8)
    if not torch.isfinite(hybrid).all() or not torch.isfinite(weak).all():
        raise RuntimeError("Weak solve produced a non-finite value.")
    print(
        f"hybrid mean={float(hybrid.mean()):.4f} weak mean={float(weak.mean()):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
