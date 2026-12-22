"""Causal spatio-temporal deformable loop with a continuous decoder.

One tied block is applied several times. Each pass uses the same deformable
attention over (t, y, x) and a different mixture of feed-forward experts.
The image is rendered by a coordinate network conditioned on those features
and a multi-resolution hash grid, instead of transposed convolution.
"""

import torch
import torch.nn as nn


class _Expert(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, tokens):
        return self.net(tokens)


class DepthProgrammedExperts(nn.Module):
    """Convex combination of a shared expert bank, programmed by loop depth."""

    def __init__(self, dim, n_experts, dropout):
        super().__init__()
        hidden = 4 * dim
        self.experts = nn.ModuleList(_Expert(dim, hidden, dropout) for _ in range(n_experts))
        self.depth_map = nn.Linear(2, n_experts)

    def forward(self, tokens, depth):
        coordinate = tokens.new_tensor([depth, 1.0 - depth])
        mix = torch.softmax(self.depth_map(coordinate), dim=0)
        mixed = tokens.new_zeros(tokens.shape)
        for weight, expert in zip(mix, self.experts):
            mixed = mixed + weight * expert(tokens)
        return mixed


def _sample_bilinear(field, y, x):
    """Bilinear sample of ``[N, C, H, W]`` at index coordinates, clamped to the grid."""
    _, _, height, width = field.shape
    y0 = y.floor().long().clamp(0, height - 1)
    x0 = x.floor().long().clamp(0, width - 1)
    y1 = (y0 + 1).clamp(max=height - 1)
    x1 = (x0 + 1).clamp(max=width - 1)
    wy = (y - y0.to(y.dtype)).clamp(0, 1).unsqueeze(-1)
    wx = (x - x0.to(x.dtype)).clamp(0, 1).unsqueeze(-1)
    laid = field.permute(0, 2, 3, 1)
    batch = torch.arange(field.shape[0], device=field.device)[:, None, None]

    def at(yy, xx):
        return laid[batch, yy, xx]

    top = at(y0, x0) * (1 - wx) + at(y0, x1) * wx
    bottom = at(y1, x0) * (1 - wx) + at(y1, x1) * wx
    return (top * (1 - wy) + bottom * wy).permute(0, 3, 1, 2)


def _sample_trilinear(volume, z, y, x, z_max):
    """Sample ``volume`` at real indices. The upper time corner never passes ``z_max``."""
    # volume: [N, C, D, H, W]; coordinates: [N, D, H, W]
    _, _, depth, height, width = volume.shape
    z0 = z.floor().long()
    z1 = torch.minimum(z0 + 1, z_max.floor().long())
    z0 = z0.clamp(0, depth - 1)
    z1 = z1.clamp(0, depth - 1)
    y0 = y.floor().long().clamp(0, height - 1)
    x0 = x.floor().long().clamp(0, width - 1)
    y1 = (y0 + 1).clamp(max=height - 1)
    x1 = (x0 + 1).clamp(max=width - 1)
    wz = (z - z0.to(z.dtype)).clamp(0, 1).unsqueeze(-1)
    wy = (y - y0.to(y.dtype)).clamp(0, 1).unsqueeze(-1)
    wx = (x - x0.to(x.dtype)).clamp(0, 1).unsqueeze(-1)
    laid = volume.permute(0, 2, 3, 4, 1)
    batch = torch.arange(volume.shape[0], device=volume.device)[:, None, None, None]

    def at(zz, yy, xx):
        return laid[batch, zz, yy, xx]

    c00 = at(z0, y0, x0) * (1 - wx) + at(z0, y0, x1) * wx
    c01 = at(z0, y1, x0) * (1 - wx) + at(z0, y1, x1) * wx
    c10 = at(z1, y0, x0) * (1 - wx) + at(z1, y0, x1) * wx
    c11 = at(z1, y1, x0) * (1 - wx) + at(z1, y1, x1) * wx
    c0 = c00 * (1 - wy) + c01 * wy
    c1 = c10 * (1 - wy) + c11 * wy
    return c0 * (1 - wz) + c1 * wz


class DeformableSTAttention(nn.Module):
    """Each query samples a few (t, y, x) locations. Time cannot move forward."""

    def __init__(self, dim, n_heads, n_points, max_context, spatial_only=False):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError("Width must be divisible by the number of heads.")
        self.n_heads = n_heads
        self.n_points = n_points
        self.max_context = max_context
        self.spatial_only = spatial_only
        self.head_dim = dim // n_heads
        self.offset = nn.Linear(dim, n_heads * n_points * 3)
        self.logit = nn.Linear(dim, n_heads * n_points)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        nn.init.zeros_(self.logit.weight)
        nn.init.zeros_(self.logit.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # (dt, dy, dx): stay, previous frame, and two spatial neighbors of that frame.
        if spatial_only:
            anchors = torch.tensor([[0, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=torch.float32)
        else:
            anchors = torch.tensor([[0, 0, 0], [-1, 0, 0], [-1, 1, 0], [-1, 0, 1]], dtype=torch.float32)
        if anchors.shape[0] != n_points:
            raise ValueError("Anchor count must match n_points.")
        self.register_buffer("anchors", anchors, persistent=False)

    def forward(self, tokens):
        batch, time, height, width, _ = tokens.shape
        offset = self.offset(tokens).view(batch, time, height, width, self.n_heads, self.n_points, 3)
        logits = self.logit(tokens).view(batch, time, height, width, self.n_heads, self.n_points)
        weights = torch.softmax(logits, dim=-1)
        values = self.value(tokens).view(batch, time, height, width, self.n_heads, self.head_dim)
        values = values.permute(0, 4, 5, 1, 2, 3).reshape(
            batch * self.n_heads, self.head_dim, time, height, width
        )

        t_query = torch.arange(time, device=tokens.device, dtype=tokens.dtype).view(1, time, 1, 1, 1, 1)
        y_query = torch.arange(height, device=tokens.device, dtype=tokens.dtype).view(1, 1, height, 1, 1, 1)
        x_query = torch.arange(width, device=tokens.device, dtype=tokens.dtype).view(1, 1, 1, width, 1, 1)
        delta = torch.tanh(offset) * tokens.new_tensor([1.0, 1.5, 1.5])
        shift = self.anchors.view(1, 1, 1, 1, 1, self.n_points, 3) + delta
        t_sample = t_query + shift[..., 0]
        y_sample = y_query + shift[..., 1]
        x_sample = x_query + shift[..., 2]
        if self.spatial_only:
            t_sample = t_query.expand_as(t_sample)
        t_sample = torch.minimum(t_sample, t_query)
        earliest = (t_query - self.max_context).clamp(min=0)
        t_sample = torch.maximum(t_sample, earliest)
        y_sample = y_sample.clamp(0, height - 1)
        x_sample = x_sample.clamp(0, width - 1)

        # [B, heads, points, T, H, W]
        t_limit = t_query.expand_as(t_sample).permute(0, 4, 5, 1, 2, 3).reshape(-1, time, height, width)
        t_sample = t_sample.permute(0, 4, 5, 1, 2, 3).reshape(-1, time, height, width)
        y_sample = y_sample.permute(0, 4, 5, 1, 2, 3).reshape(-1, time, height, width)
        x_sample = x_sample.permute(0, 4, 5, 1, 2, 3).reshape(-1, time, height, width)
        values = values.unsqueeze(1).expand(-1, self.n_points, -1, -1, -1, -1).contiguous()
        values = values.reshape(-1, self.head_dim, time, height, width)
        sampled = _sample_trilinear(values, t_sample, y_sample, x_sample, t_limit)
        sampled = sampled.view(batch, self.n_heads, self.n_points, time, height, width, self.head_dim)
        sampled = sampled.permute(0, 3, 4, 5, 1, 2, 6)
        mixed = (sampled * weights.unsqueeze(-1)).sum(dim=5)
        mixed = mixed.reshape(batch, time, height, width, -1)
        return self.out(mixed)


class _PlainFeedForward(nn.Module):
    """One feed-forward map. Used when the depth-programmed expert bank is ablated."""

    def __init__(self, dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, tokens, depth):
        del depth
        return self.net(tokens)


class _STBlock(nn.Module):
    def __init__(
        self,
        dim,
        n_heads,
        n_points,
        max_context,
        n_experts,
        dropout,
        use_experts=True,
        spatial_only=False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = DeformableSTAttention(dim, n_heads, n_points, max_context, spatial_only=spatial_only)
        self.norm2 = nn.LayerNorm(dim)
        if use_experts:
            self.experts = DepthProgrammedExperts(dim, n_experts, dropout)
        else:
            self.experts = _PlainFeedForward(dim, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens, depth):
        tokens = tokens + self.drop(self.attn(self.norm1(tokens)))
        tokens = tokens + self.drop(self.experts(self.norm2(tokens), depth))
        return tokens


class ConvDecoder(nn.Module):
    """Bilinear upsample from the patch grid, with two 3x3 convolutions."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, tokens, height, width):
        image = self.net(tokens.permute(0, 3, 1, 2))
        if image.shape[-2:] != (height, width):
            raise RuntimeError(f"Conv decoder returned {tuple(image.shape[-2:])}, expected {(height, width)}.")
        return image


class UnetrWrap(nn.Module):
    """The replica UNETR decoder, fed by patch features instead of transformer tokens."""

    def __init__(self, dim):
        super().__init__()
        from src.model import UNETRDecoder

        self.inner = UNETRDecoder(dim, 1)

    def forward(self, tokens, height, width):
        image = self.inner(tokens.permute(0, 3, 1, 2))
        if image.shape[-2:] != (height, width):
            raise RuntimeError(f"UNETR decoder returned {tuple(image.shape[-2:])}, expected {(height, width)}.")
        return image


class _HashGrid(nn.Module):
    def __init__(self, n_levels=4, n_features=2, table_size=2**12, base_resolution=4):
        super().__init__()
        self.n_features = n_features
        self.table_size = table_size
        self.resolutions = [base_resolution * (2**level) for level in range(n_levels)]
        self.table = nn.Parameter(torch.randn(n_levels, table_size, n_features) * 0.01)

    def forward(self, xy):
        # xy: [..., 2] in (0, 1)
        parts = []
        for level, resolution in enumerate(self.resolutions):
            pos = xy * resolution
            x0 = pos[..., 0].floor()
            y0 = pos[..., 1].floor()
            wx = (pos[..., 0] - x0).unsqueeze(-1)
            wy = (pos[..., 1] - y0).unsqueeze(-1)
            x0 = x0.long()
            y0 = y0.long()
            corners = []
            weights = []
            for ix, iy, weight in (
                (x0, y0, (1 - wx) * (1 - wy)),
                (x0 + 1, y0, wx * (1 - wy)),
                (x0, y0 + 1, (1 - wx) * wy),
                (x0 + 1, y0 + 1, wx * wy),
            ):
                hashed = (ix * 73856093) ^ (iy * 19349663)
                index = hashed.remainder(self.table_size)
                corners.append(self.table[level][index] * weight)
            parts.append(corners[0] + corners[1] + corners[2] + corners[3])
        return torch.cat(parts, dim=-1)


def _fourier(xy, n_freq=4):
    frequencies = xy.new_tensor([2.0**k for k in range(n_freq)])
    angles = xy.unsqueeze(-1) * frequencies * torch.pi
    encoded = torch.cat((angles.sin(), angles.cos()), dim=-1)
    return encoded.flatten(-2)


class HashINRDecoder(nn.Module):
    def __init__(
        self,
        dim,
        n_levels=4,
        n_features=2,
        table_size=2**12,
        mlp_width=128,
        base_resolution=4,
    ):
        super().__init__()
        self.hash = _HashGrid(
            n_levels=n_levels,
            n_features=n_features,
            table_size=table_size,
            base_resolution=base_resolution,
        )
        hash_dim = len(self.hash.resolutions) * self.hash.n_features
        fourier_dim = 2 * 2 * 4
        self.gamma = nn.Linear(dim, hash_dim)
        self.beta = nn.Linear(dim, hash_dim)
        nn.init.zeros_(self.gamma.weight)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)
        hidden = max(mlp_width // 2, 1)
        self.mlp = nn.Sequential(
            nn.Linear(hash_dim + fourier_dim + dim, mlp_width),
            nn.SiLU(),
            nn.Linear(mlp_width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, tokens, height, width):
        # tokens: [N, gh, gw, C]
        count, grid_h, grid_w, _ = tokens.shape
        device = tokens.device
        ys = (torch.arange(height, device=device) + 0.5) / height
        xs = (torch.arange(width, device=device) + 0.5) / width
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        xy = torch.stack((grid_x, grid_y), dim=-1)
        feat_x = (grid_x * grid_w - 0.5).clamp(0, grid_w - 1).unsqueeze(0).expand(count, -1, -1)
        feat_y = (grid_y * grid_h - 0.5).clamp(0, grid_h - 1).unsqueeze(0).expand(count, -1, -1)
        sampled = _sample_bilinear(tokens.permute(0, 3, 1, 2), feat_y, feat_x).permute(0, 2, 3, 1)
        hashed = self.hash(xy).unsqueeze(0).expand(count, -1, -1, -1)
        modulated = self.gamma(sampled) * hashed + self.beta(sampled)
        frequencies = _fourier(xy).unsqueeze(0).expand(count, -1, -1, -1)
        intensity = self.mlp(torch.cat((modulated, frequencies, sampled), dim=-1))
        return torch.sigmoid(intensity).permute(0, 3, 1, 2)


class STDeformableLoop(nn.Module):
    """Patches, one causal deformable loop, then a hash-grid coordinate decode."""

    def __init__(
        self,
        embed_dim=128,
        num_heads=4,
        max_context=3,
        dropout=0.1,
        patch_size=4,
        n_loops=4,
        n_experts=4,
        use_experts=True,
        decoder="hash",
    ):
        super().__init__()
        self.patch_size = patch_size
        self.n_loops = n_loops
        self.patch = nn.Conv2d(1, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.future = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.block = _STBlock(
            embed_dim,
            num_heads,
            n_points=4,
            max_context=max_context,
            n_experts=n_experts,
            dropout=dropout,
            use_experts=use_experts,
        )
        if decoder == "hash":
            self.decoder = HashINRDecoder(embed_dim)
        elif decoder == "unetr":
            self.decoder = UnetrWrap(embed_dim)
        elif decoder == "conv":
            self.decoder = ConvDecoder(embed_dim)
        else:
            raise ValueError(f"Unknown decoder {decoder!r}.")
        self.aux_loss = None

    def forward(self, images):
        # images: [batch, time, 1, height, width] -> [batch, time + 1, 1, height, width]
        batch, time, _, height, width = images.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("Image size must be divisible by the patch size.")
        flat = images.reshape(batch * time, 1, height, width)
        tokens = self.patch(flat)
        grid_h, grid_w = tokens.shape[-2:]
        tokens = tokens.view(batch, time, -1, grid_h, grid_w).permute(0, 1, 3, 4, 2)
        future = self.future.view(1, 1, 1, 1, -1).expand(batch, 1, grid_h, grid_w, -1)
        tokens = torch.cat((tokens, future), dim=1)

        passes = self.n_loops
        if self.training and self.n_loops > 1:
            passes = int(torch.randint(2, self.n_loops + 1, (1,)).item())
        for step in range(passes):
            depth = 0.0 if passes == 1 else step / (passes - 1)
            tokens = self.block(tokens, depth)
        self.aux_loss = tokens.new_zeros(())

        frames = tokens.reshape(batch * (time + 1), grid_h, grid_w, -1)
        rendered = self.decoder(frames, height, width)
        return rendered.view(batch, time + 1, 1, height, width)


class SpatialMixBlock(nn.Module):
    """Spatial-only deformable attention on one patch grid. Time does not move."""

    def __init__(self, dim, n_heads, max_context, dropout):
        super().__init__()
        self.block = _STBlock(
            dim,
            n_heads,
            n_points=4,
            max_context=max_context,
            n_experts=1,
            dropout=dropout,
            use_experts=False,
            spatial_only=True,
        )

    def forward(self, tokens):
        return self.block(tokens, 0.0)
