"""Landweber iteration and shifted-L1 FISTA."""

import torch


def _residual(op, image, measurement):
    return torch.linalg.vector_norm((op.forward(image) - measurement).flatten(1), dim=1)


def landweber(op, measurement, max_iter=19):
    """Gradient descent on ``1/2 ||A x - y||^2`` with step ``1/||A* A||``.

    Starts at ``1e-8`` and keeps the last iterate whose residual did not increase.
    ``measurement`` has shape ``[batch, n_angles, n_det]``.
    """
    batch = measurement.shape[0]
    step = 1.0 / op.norm_sq
    image = torch.full(
        (batch, op.img_size, op.img_size),
        1e-8,
        device=measurement.device,
        dtype=measurement.dtype,
    )
    residual = _residual(op, image, measurement)
    active = torch.ones(batch, dtype=torch.bool, device=measurement.device)
    for _ in range(max_iter):
        candidate = image - step * op.adjoint(op.forward(image) - measurement)
        residual_new = _residual(op, candidate, measurement)
        accept = active & (residual_new <= residual)
        if not torch.any(accept):
            break
        image = torch.where(accept[:, None, None], candidate, image)
        residual = torch.where(accept, residual_new, residual)
        active = accept
    return image


def _soft_threshold(values, threshold):
    return torch.sign(values) * torch.clamp(values.abs() - threshold, min=0)


def fista(op, measurement, prior, alpha, max_iter=80, noise_level=0.05, discrepancy=1.2):
    """FISTA for ``1/2 ||A x - y||^2 + alpha ||x - prior||_1``.

    The proximal map is a soft-threshold shifted by ``prior``. Each sample stops
    when the residual increases or falls to ``discrepancy`` times the expected
    noise norm, which is the paper's discrepancy loop. ``prior`` is ``[batch, H, W]``.
    """
    batch = measurement.shape[0]
    step = 1.0 / op.norm_sq
    threshold = step * float(alpha)
    image = torch.zeros(
        batch, op.img_size, op.img_size, device=measurement.device, dtype=measurement.dtype
    )
    momentum = image.clone()
    pace = torch.ones(batch, device=measurement.device, dtype=measurement.dtype)
    residual = _residual(op, image, measurement)
    n_meas = measurement.shape[-1] * measurement.shape[-2]
    sigma = noise_level * measurement.abs().amax(dim=(-1, -2))
    floor = discrepancy * sigma * (n_meas ** 0.5)
    active = residual > floor
    for _ in range(max_iter):
        if not torch.any(active):
            break
        gradient = op.adjoint(op.forward(momentum) - measurement)
        proximal_in = momentum - step * gradient
        candidate = prior + _soft_threshold(proximal_in - prior, threshold)
        pace_new = (1.0 + torch.sqrt(1.0 + 4.0 * pace ** 2)) / 2.0
        weight = ((pace - 1.0) / pace_new)[:, None, None]
        momentum_new = candidate + weight * (candidate - image)
        residual_new = _residual(op, candidate, measurement)
        accept = active & (residual_new <= residual)
        if not torch.any(accept):
            break
        mask = accept[:, None, None]
        image = torch.where(mask, candidate, image)
        momentum = torch.where(mask, momentum_new, momentum)
        pace = torch.where(accept, pace_new, pace)
        residual = torch.where(accept, residual_new, residual)
        active = accept & (residual > floor)
    return image
