"""Weak-form test functions and diagnostics for the TCR solve."""

import math

import numpy as np
import torch


def gaussian_moments(img_size, n_side=7, sigma=2.0, device=None, dtype=torch.float32):
    """Gaussian test functions on an ``n_side`` grid, each normalized to L1 = 1.

    Returns ``phi`` with shape ``[M, H, W]`` and the spatial gradients
    ``(dphi_y, dphi_x)`` with the same shape.
    """
    centers = np.linspace(0.0, img_size - 1.0, n_side)
    yy, xx = np.meshgrid(
        np.arange(img_size, dtype=np.float64),
        np.arange(img_size, dtype=np.float64),
        indexing="ij",
    )
    rows = []
    for cy in centers:
        for cx in centers:
            phi = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma ** 2))
            mass = phi.sum()
            if mass <= 0:
                raise RuntimeError("Gaussian test function vanished.")
            rows.append(phi / mass)
    phi = torch.tensor(np.stack(rows, axis=0), device=device, dtype=dtype)
    dphi_y, dphi_x = _spatial_gradient(phi)
    return phi, dphi_y, dphi_x


def _spatial_gradient(field):
    """Central differences on ``[M, H, W]``, one-sided at the border."""
    dy = torch.zeros_like(field)
    dx = torch.zeros_like(field)
    dy[:, 1:-1] = 0.5 * (field[:, 2:] - field[:, :-2])
    dy[:, 0] = field[:, 1] - field[:, 0]
    dy[:, -1] = field[:, -1] - field[:, -2]
    dx[:, :, 1:-1] = 0.5 * (field[:, :, 2:] - field[:, :, :-2])
    dx[:, :, 0] = field[:, :, 1] - field[:, :, 0]
    dx[:, :, -1] = field[:, :, -1] - field[:, :, -2]
    return dy, dx


def moment_matrix(phi):
    """``[M, H*W]`` matrix of the test functions."""
    return phi.reshape(phi.shape[0], -1)


def apply_moments(phi, image):
    """``image`` is ``[B, H, W]``. Returns moments ``[B, M]``."""
    return torch.einsum("mhw,bhw->bm", phi, image)


def apply_moments_adjoint(phi, moments):
    """Adjoint of ``apply_moments``. ``moments`` is ``[B, M]``."""
    return torch.einsum("mhw,bm->bhw", phi, moments)


def operator_norm_sq(phi, n_iter=30):
    """Largest eigenvalue of ``Phi^T Phi``."""
    flat = moment_matrix(phi)
    vector = torch.randn(flat.shape[1], device=phi.device, dtype=phi.dtype)
    vector = vector / torch.linalg.vector_norm(vector).clamp_min(1e-12)
    eigenvalue = vector.new_tensor(1.0)
    for _ in range(n_iter):
        moments = flat @ vector
        vector = flat.T @ moments
        eigenvalue = torch.linalg.vector_norm(vector)
        vector = vector / eigenvalue.clamp_min(1e-12)
    return float(eigenvalue)


def weak_causal_residual(phi, image, prior):
    """Mean ``||Phi (x - prior)||_2`` over the batch."""
    delta = apply_moments(phi, image) - apply_moments(phi, prior)
    return float(torch.linalg.vector_norm(delta, dim=1).mean())


def estimate_velocity(phi, dphi_y, dphi_x, current, previous, delta=1.0, ridge=1e-3):
    """Weak optical flow. ``current`` and ``previous`` are ``[B, H, W]``.

    Minimizes ``||Phi (x_t - x_{t-1}) + G(v, x_{t-1})||^2 + ridge ||v||^2``.
    ``delta`` is unused weight on the field regularizer besides the ridge; the
    quadratic field term is applied separately when requested.
    """
    del delta
    batch, height, width = current.shape
    n_pix = height * width
    target = apply_moments(phi, current - previous)
    # G_j = sum_i x_i (v_y dy phi_j + v_x dx phi_j)
    weighted_y = dphi_y[None] * previous[:, None]
    weighted_x = dphi_x[None] * previous[:, None]
    design_y = weighted_y.reshape(batch, phi.shape[0], n_pix)
    design_x = weighted_x.reshape(batch, phi.shape[0], n_pix)
    design = torch.cat((design_y, design_x), dim=-1)
    gram = design @ design.transpose(1, 2)
    eye = torch.eye(phi.shape[0], device=current.device, dtype=current.dtype)
    gram = gram + ridge * eye
    rhs = -target
    coeff = torch.linalg.solve(gram.cpu(), rhs.cpu().unsqueeze(-1)).squeeze(-1).to(current.device)
    flow = (design.transpose(1, 2) @ coeff.unsqueeze(-1)).squeeze(-1)
    velocity_y = flow[:, :n_pix].reshape(batch, height, width)
    velocity_x = flow[:, n_pix:].reshape(batch, height, width)
    return velocity_y, velocity_x


def dynamics_target(phi, dphi_y, dphi_x, previous, velocity_y, velocity_x):
    """Moments that ``Phi x_t`` should match under weak transport."""
    flux_y = torch.einsum("mhw,bhw->bm", dphi_y, velocity_y * previous)
    flux_x = torch.einsum("mhw,bhw->bm", dphi_x, velocity_x * previous)
    return apply_moments(phi, previous) - flux_y - flux_x


def weak_dynamics_residual(phi, dphi_y, dphi_x, current, previous, velocity_y, velocity_x):
    """``||Phi(x_t - x_{t-1}) + G(v, x_{t-1})||_2``, mean over the batch."""
    moments = apply_moments(phi, current - previous)
    flux_y = torch.einsum("mhw,bhw->bm", dphi_y, velocity_y * previous)
    flux_x = torch.einsum("mhw,bhw->bm", dphi_x, velocity_x * previous)
    residual = moments + flux_y + flux_x
    return float(torch.linalg.vector_norm(residual, dim=1).mean())


def finite_difference_dynamics(current, previous, velocity_y, velocity_x):
    """Pointwise continuity residual, mean L2 over the batch."""
    flux_y = velocity_y * previous
    flux_x = velocity_x * previous
    div = torch.zeros_like(current)
    div[:, 1:-1] += 0.5 * (flux_y[:, 2:] - flux_y[:, :-2])
    div[:, 0] += flux_y[:, 1] - flux_y[:, 0]
    div[:, -1] += flux_y[:, -1] - flux_y[:, -2]
    div[:, :, 1:-1] += 0.5 * (flux_x[:, :, 2:] - flux_x[:, :, :-2])
    div[:, :, 0] += flux_x[:, :, 1] - flux_x[:, :, 0]
    div[:, :, -1] += flux_x[:, :, -1] - flux_x[:, :, -2]
    residual = current - previous + div
    return float(torch.linalg.vector_norm(residual.flatten(1), dim=1).mean())


def effective_rank(sequence):
    """Entropy effective rank of one centered sequence ``[T, H, W]``."""
    matrix = sequence.detach().cpu().reshape(sequence.shape[0], -1).T
    matrix = matrix - matrix.mean(dim=1, keepdim=True)
    singular = torch.linalg.svdvals(matrix)
    energy = singular ** 2
    total = energy.sum().clamp_min(1e-12)
    prob = energy / total
    entropy = -(prob * torch.log(prob.clamp_min(1e-12))).sum()
    return float(torch.exp(entropy))


def sequence_diagnostics(phi, dphi_y, dphi_x, reco, prior):
    """Stability and weak-consistency numbers for a batch ``[B, T, H, W]``."""
    batch, n_frames, _, _ = reco.shape
    ranks = []
    smooth = []
    mass = []
    highfreq = []
    weak_dyn = []
    fd_dyn = []
    weak_causal = []
    for sample in range(batch):
        ranks.append(effective_rank(reco[sample]))
        delta = reco[sample, 1:] - reco[sample, :-1]
        smooth.append(float((delta ** 2).mean()))
        masses = reco[sample].flatten(1).sum(dim=1)
        mass.append(float(masses.std(unbiased=False) / masses[0].clamp_min(1e-8)))
        gy = reco[sample, :, 1:, :] - reco[sample, :, :-1, :]
        gx = reco[sample, :, :, 1:] - reco[sample, :, :, :-1]
        highfreq.append(float((gy ** 2).mean() + (gx ** 2).mean()))
    for time in range(n_frames):
        weak_causal.append(weak_causal_residual(phi, reco[:, time], prior[:, time]))
    for time in range(1, n_frames):
        velocity_y, velocity_x = estimate_velocity(
            phi, dphi_y, dphi_x, reco[:, time], reco[:, time - 1]
        )
        weak_dyn.append(
            weak_dynamics_residual(
                phi, dphi_y, dphi_x, reco[:, time], reco[:, time - 1], velocity_y, velocity_x
            )
        )
        fd_dyn.append(
            finite_difference_dynamics(reco[:, time], reco[:, time - 1], velocity_y, velocity_x)
        )
    return {
        "effective_rank": float(np.mean(ranks)),
        "temporal_smoothness": float(np.mean(smooth)),
        "mass_variation": float(np.mean(mass)),
        "highfreq_energy": float(np.mean(highfreq)),
        "weak_causal": float(np.mean(weak_causal)),
        "weak_dynamics": float(np.mean(weak_dyn)),
        "fd_dynamics": float(np.mean(fd_dyn)),
    }


def n_moments(n_side):
    return n_side * n_side


def default_side(img_size, fraction=0.05):
    """Grid side whose squared size is closest to ``fraction`` of the pixel count."""
    target = max(1.0, fraction * img_size * img_size)
    side = int(round(math.sqrt(target)))
    return max(2, side)
