"""Dynamic affine phantoms: 3-5 shapes and one rigid-style affine motion."""

import numpy as np
import torch
import torch.nn.functional as F


def _T_rotate(alpha):
    c, s = np.cos(alpha), np.sin(alpha)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def _T_scale(a, b):
    return np.array([[a, 0.0, 0.0], [0.0, b, 0.0], [0.0, 0.0, 1.0]])


def _T_hshear(sh):
    return np.array([[1.0, sh, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def _T_vshear(sv):
    return np.array([[1.0, 0.0, 0.0], [sv, 1.0, 0.0], [0.0, 0.0, 1.0]])


def _T_translate(x, y):
    return np.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])


def _outside_disk(n):
    center = int((n - 2) / 2)
    radius = max(center, 1)
    yy, xx = np.ogrid[:n, :n]
    return ((xx - center) / radius) ** 2 + ((yy - center) / radius) ** 2 > 1


def _upper(lo, *bounds):
    hi = int(np.floor(min(bounds)))
    return max(lo, hi)


def _static_phantom(n, rng):
    """3-5 circles, ellipses, or rectangles near the image center.

    Gray values match the public generator (about 10-130) and may overlap.
    """
    image = np.zeros((n, n), dtype=np.float64)
    size_for_objects = int(2 / 3 * n)
    half = size_for_objects / 2
    n_objects = rng.randint(3, 5)
    lo = max(1, int(n / 15))
    for _ in range(n_objects):
        kind = rng.randint(1, 3)
        center = (
            rng.randint(int(0.4 * n), int(0.6 * n)),
            rng.randint(int(0.4 * n), int(0.6 * n)),
        )
        cx, cy = center
        reach_x = half - abs(half - cx)
        reach_y = half - abs(half - cy)
        if kind == 1:
            radius = rng.randint(lo, _upper(lo, n / 2 - abs(half - cx), n / 2 - abs(half - cy)))
            gray = rng.randint(10, 130)
            yy, xx = np.ogrid[:n, :n]
            image[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2] += gray
        elif kind == 2:
            a = rng.randint(lo, _upper(lo, reach_x, reach_y))
            f1_x = rng.randint(1, a)
            y_room = int(np.sqrt(max(a ** 2 - f1_x ** 2, 0)))
            f1 = (cx + f1_x, cy + rng.randint(0, y_room))
            f2 = (2 * cx - f1[0], 2 * cy - f1[1])
            gray = rng.randint(10, 130)
            yy, xx = np.ogrid[:n, :n]
            dist = np.sqrt((xx - f1[0]) ** 2 + (yy - f1[1]) ** 2) + np.sqrt(
                (xx - f2[0]) ** 2 + (yy - f2[1]) ** 2
            )
            image[dist <= 2 * a] += gray
        else:
            x_len = rng.randint(lo, _upper(lo, size_for_objects - cx, cx))
            y_len = rng.randint(lo, _upper(lo, size_for_objects - cy, cy))
            gray = rng.randint(10, 130)
            yy, xx = np.ogrid[:n, :n]
            image[(np.abs(xx - cx) <= x_len) & (np.abs(yy - cy) <= y_len)] += gray
    return image


def _warp(image, matrix_inv):
    """Sample ``image`` at ``matrix_inv @ output_pixel``. Bicubic, zero outside."""
    n = image.shape[0]
    ys, xs = torch.meshgrid(
        torch.arange(n, dtype=torch.float32),
        torch.arange(n, dtype=torch.float32),
        indexing="ij",
    )
    coords = torch.stack([xs.reshape(-1), ys.reshape(-1), torch.ones(n * n)], dim=0)
    src = matrix_inv @ coords
    src_x = src[0].reshape(1, n, n)
    src_y = src[1].reshape(1, n, n)
    grid = torch.stack(
        (2 * src_x / (n - 1) - 1, 2 * src_y / (n - 1) - 1),
        dim=-1,
    )
    out = F.grid_sample(
        image.view(1, 1, n, n),
        grid,
        mode="bicubic",
        padding_mode="zeros",
        align_corners=True,
    )
    return out[0, 0].clamp(min=0)


def _affine_sequence(phantom, n_frames, rng):
    """Interpolate 2-4 of rotation, shift, scale, and shear. Reject disk exits."""
    n = phantom.shape[0]
    shift_max = int(n / 4)
    chosen = rng.sample(range(4), k=rng.randint(2, 4))
    rotation_total = rng.uniform(-np.pi / 8, np.pi / 8) if 0 in chosen else 0.0
    shift_total = (
        [rng.randint(-shift_max, shift_max), rng.randint(-shift_max, shift_max)]
        if 1 in chosen
        else [0, 0]
    )
    scale_total = (
        [rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1)] if 2 in chosen else [1.0, 1.0]
    )
    shear_total = (
        [rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1)] if 3 in chosen else [0.0, 0.0]
    )
    outside = _outside_disk(n)
    base = torch.from_numpy(phantom.astype(np.float32))
    frames = []
    center = float(int(n / 2))
    schedules = [
        np.linspace(0, rotation_total, n_frames),
        np.linspace(0, shift_total[0], n_frames),
        np.linspace(0, shift_total[1], n_frames),
        np.linspace(1, scale_total[0], n_frames),
        np.linspace(1, scale_total[1], n_frames),
        np.linspace(0, shear_total[0], n_frames),
        np.linspace(0, shear_total[1], n_frames),
    ]
    for values in zip(*schedules):
        alpha, shift_x, shift_y, scale_x, scale_y, h_shear, v_shear = values
        trafo = (
            _T_rotate(alpha)
            @ _T_translate(shift_x, shift_y)
            @ _T_scale(scale_x, scale_y)
            @ _T_vshear(v_shear)
            @ _T_hshear(h_shear)
        )
        centered = _T_translate(center, center) @ trafo @ _T_translate(-center, -center)
        matrix_inv = torch.from_numpy(np.linalg.inv(centered).astype(np.float32))
        frame = _warp(base, matrix_inv)
        # Drop bicubic speckle below one gray level so the disk test matches an 8-bit phantom.
        frame = torch.where(frame >= 1.0, frame, torch.zeros_like(frame))
        if float(frame.numpy()[outside].max()) > 0:
            return None
        frames.append(frame.numpy())
    sequence = np.stack(frames, axis=0)
    span = float(sequence.max() - sequence.min())
    if span <= 0:
        return None
    return (sequence - sequence.min()) / span


def generate_sequences(n_sequences, img_size, n_frames, rng, max_tries=400):
    """Return ``[n_sequences, n_frames, img_size, img_size]`` in ``[0, 1]``."""
    sequences = []
    for index in range(n_sequences):
        sequence = None
        for _ in range(max_tries):
            phantom = _static_phantom(img_size, rng)
            peak = phantom.max()
            if peak <= 0:
                continue
            sequence = _affine_sequence(phantom / peak * 255.0, n_frames, rng)
            if sequence is not None:
                break
        if sequence is None:
            raise RuntimeError(f"Could not place phantom {index} inside the disk.")
        sequences.append(sequence.astype(np.float32))
    return np.stack(sequences, axis=0)
