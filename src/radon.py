"""Parallel-beam Radon transform with a matched adjoint."""

import numpy as np
import torch


def equispaced_angles(n_angles):
    return np.linspace(0.0, np.pi, n_angles, endpoint=False)


def interleaved_angles(time_index, n_angles, n_dynamic_times):
    """Angle set at ``time_index`` (>= 2), strided the way the public CT class is."""
    angles_all = np.linspace(0.0, np.pi, n_angles * n_dynamic_times, endpoint=False)
    return angles_all[(time_index - 2) :: n_dynamic_times]


class ParallelBeam:
    """Pixel-driven Radon transform on ``[-1, 1]^2`` with detector bins in ``[-1, 1]``.

    The matrix is the weight of each pixel in each detector bin, so the adjoint is the
    transpose and ``<Ax, y> = <x, A* y>``.
    """

    def __init__(self, img_size, n_det, angles, device):
        self.img_size = img_size
        self.n_det = n_det
        self.angles = np.asarray(angles, dtype=np.float64)
        weight = self._weights(img_size, n_det, self.angles)
        self.weight = torch.from_numpy(weight).to(device)
        self.norm_sq = self._power_norm_sq(self.weight)

    @staticmethod
    def _weights(img_size, n_det, angles):
        dx = 2.0 / img_size
        xs = (np.arange(img_size) + 0.5) * dx - 1.0
        ys = 1.0 - (np.arange(img_size) + 0.5) * dx
        xx, yy = np.meshgrid(xs, ys, indexing="xy")
        ds = 2.0 / n_det
        weights = np.zeros((len(angles), n_det, img_size, img_size), dtype=np.float32)
        for index, phi in enumerate(angles):
            s = xx * np.cos(phi) + yy * np.sin(phi)
            u = (s + 1.0) / ds - 0.5
            u0 = np.floor(u).astype(np.int32)
            frac = (u - u0).astype(np.float32)
            for offset, bin_weight in ((0, 1.0 - frac), (1, frac)):
                bins = u0 + offset
                valid = (bins >= 0) & (bins < n_det) & (bin_weight > 0)
                rows, cols = np.nonzero(valid)
                np.add.at(
                    weights[index],
                    (bins[rows, cols], rows, cols),
                    bin_weight[rows, cols] * np.float32(dx),
                )
        return weights

    @staticmethod
    def _power_norm_sq(weight, n_iter=30):
        v = torch.randn(weight.shape[-2:], device=weight.device, dtype=weight.dtype)
        v = v / torch.linalg.vector_norm(v)
        eigenvalue = v.new_tensor(1.0)
        for _ in range(n_iter):
            forward = torch.einsum("adhw,hw->ad", weight, v)
            v = torch.einsum("adhw,ad->hw", weight, forward)
            eigenvalue = torch.linalg.vector_norm(v)
            v = v / eigenvalue
        return float(eigenvalue)

    def forward(self, image):
        return torch.einsum("adhw,...hw->...ad", self.weight, image)

    def adjoint(self, sinogram):
        return torch.einsum("adhw,...ad->...hw", self.weight, sinogram)


class OperatorBank:
    def __init__(self, img_size, n_det, device):
        self.img_size = img_size
        self.n_det = n_det
        self.device = device
        self._cache = {}

    def get(self, angles):
        key = tuple(np.round(np.asarray(angles, dtype=np.float64), decimals=8))
        if key not in self._cache:
            self._cache[key] = ParallelBeam(self.img_size, self.n_det, key, self.device)
        return self._cache[key]


def check_adjoint(op, tol=1e-4):
    image = torch.randn(op.img_size, op.img_size, device=op.weight.device)
    sinogram = torch.randn(op.angles.shape[0], op.n_det, device=op.weight.device)
    left = torch.sum(op.forward(image) * sinogram)
    right = torch.sum(image * op.adjoint(sinogram))
    scale = torch.maximum(left.abs(), right.abs()).clamp_min(1e-8)
    mismatch = float((left - right).abs() / scale)
    if mismatch > tol:
        raise RuntimeError(f"Radon adjoint mismatch {mismatch:.3e} exceeds {tol:.3e}.")
    return mismatch
