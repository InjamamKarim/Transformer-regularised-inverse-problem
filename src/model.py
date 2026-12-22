"""Spatial-temporal transformer for causal next-frame prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbed(nn.Module):
    def __init__(self, in_channels, patch_size, embed_dim):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


class RotaryPositionalEmbeddings(nn.Module):
    def __init__(self, head_dim, base=10_000):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE head dimension must be even.")
        self.head_dim = head_dim
        self.base = base

    def forward(self, x):
        # x: [batch, heads, length, head_dim]
        length = x.shape[-2]
        theta = 1.0 / (
            self.base
            ** (torch.arange(0, self.head_dim, 2, device=x.device, dtype=x.dtype) / self.head_dim)
        )
        position = torch.arange(length, device=x.device, dtype=x.dtype)
        angles = torch.outer(position, theta).repeat_interleave(2, dim=-1)
        cos = angles.cos()[None, None, :, :]
        sin = angles.sin()[None, None, :, :]
        rotated = torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)
        return x * cos + rotated * sin


class MultiHeadAttentionRope(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("Embedding dimension must be divisible by the number of heads.")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.rope = RotaryPositionalEmbeddings(self.head_dim)
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.zeros_(self.qkv.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False, attn_mask=None, is_causal=False):
        del key_padding_mask, need_weights, is_causal
        batch, length, embed = query.shape
        q, k, v = self.qkv(query).chunk(3, dim=-1)

        def split(tensor):
            return tensor.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = split(q), split(k), split(v)
        q = self.rope(q)
        k = self.rope(k)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn = attn.transpose(1, 2).contiguous().view(batch, length, embed)
        return self.out_proj(attn), None


class CrossFrameEncoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid = out_channels // 2
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, mid, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(mid, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

    def forward(self, x):
        x = x.permute(0, 2, 1, 3, 4)
        x = self.encoder(x)
        return x.permute(0, 2, 1, 3, 4)


class FrameEncoder2d(nn.Module):
    """Per-frame spatial encoder. Adjacent frames are not mixed."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid = out_channels // 2
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(mid, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

    def forward(self, x):
        batch, time, channels, height, width = x.shape
        feat = self.encoder(x.reshape(batch * time, channels, height, width))
        return feat.view(batch, time, -1, height, width)


class IdentityEncoder(nn.Module):
    def forward(self, x):
        return x


class CausalTimeMix(nn.Module):
    """Causal 1D convolution over time, applied at every spatial location."""

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size)

    def forward(self, x):
        batch, time, channels, height, width = x.shape
        laid = x.permute(0, 3, 4, 2, 1).reshape(batch * height * width, channels, time)
        laid = F.pad(laid, (self.kernel_size - 1, 0))
        mixed = self.conv(laid)
        return mixed.view(batch, height, width, channels, time).permute(0, 4, 3, 1, 2)


class TemporalBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout):
        super().__init__()
        self.attn = MultiHeadAttentionRope(embed_dim, num_heads, dropout)
        self.dropout_attn = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.linear1 = nn.Linear(embed_dim, 4 * embed_dim)
        self.dropout_hidden = nn.Dropout(dropout)
        self.linear2 = nn.Linear(4 * embed_dim, embed_dim)
        self.dropout_ff = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.activation = nn.ReLU()

    def forward(self, x, attn_mask):
        attn, _ = self.attn(x, x, x, attn_mask=attn_mask)
        x = self.norm1(x + self.dropout_attn(attn))
        hidden = self.linear2(self.dropout_hidden(self.activation(self.linear1(x))))
        return self.norm2(x + self.dropout_ff(hidden))


def sliding_causal_mask(length, window, device, dtype):
    """Additive mask. Each token sees itself and at most ``window`` past tokens.

    The blocked score is a large finite value. ``float`` minimum overflows CUDA
    scaled-dot-product attention and can wipe the frame.
    """
    index = torch.arange(length, device=device)
    blocked = (index[None, :] > index[:, None]) | (index[None, :] < (index[:, None] - window))
    mask = torch.zeros(length, length, device=device, dtype=dtype)
    return mask.masked_fill(blocked, -1.0e4)


class UNETRDecoder(nn.Module):
    """Two stride-2 upsamples from the patch grid, with the public skip layout scaled to width 128."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.deconv1 = nn.ConvTranspose2d(in_channels, 64, kernel_size=2, stride=2)
        self.deconv2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.skip1 = nn.Sequential(
            nn.ConvTranspose2d(in_channels, 64, kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.skip2 = nn.Sequential(
            nn.ConvTranspose2d(in_channels, 64, kernel_size=2, stride=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        skip1 = self.skip1(x)
        hidden = self.conv1(torch.cat((skip1, self.deconv1(x)), dim=1))
        skip2 = self.skip2(x)
        hidden = self.deconv2(hidden)
        return self.conv2(torch.cat((skip2, hidden), dim=1))


class NextFramePredictor(nn.Module):
    def __init__(
        self,
        in_channels=1,
        latent_channels=32,
        patch_size=4,
        embed_dim=128,
        num_heads=4,
        num_layers=3,
        out_channels=1,
        max_context=3,
        dropout=0.1,
        backbone="transformer",
    ):
        super().__init__()
        self.patch_size = patch_size
        self.max_context = max_context
        self.backbone = backbone
        self.aux_loss = None
        # Ablations of the deformable loop. `stdeform` keeps experts, 4 passes, and the hash decoder.
        core_config = {
            "stdeform": {"use_experts": True, "n_loops": 4, "decoder": "hash"},
            "st_noexpert": {"use_experts": False, "n_loops": 4, "decoder": "hash"},
            "st_noloop": {"use_experts": True, "n_loops": 1, "decoder": "hash"},
            "st_unetr": {"use_experts": True, "n_loops": 4, "decoder": "unetr"},
            "st_conv": {"use_experts": True, "n_loops": 4, "decoder": "conv"},
        }
        if backbone in core_config:
            from src.stloop import STDeformableLoop

            self.core = STDeformableLoop(
                embed_dim=embed_dim,
                num_heads=num_heads,
                max_context=max_context,
                dropout=dropout,
                patch_size=patch_size,
                **core_config[backbone],
            )
            return

        from src.backbones import build_temporal

        self.encoder = CrossFrameEncoder(in_channels, latent_channels)
        self.patch_embed = PatchEmbed(latent_channels, patch_size, embed_dim)
        hash_temporal = {
            "hashdec": ("transformer", 3),
            "hashdec2": ("transformer", 2),
            "hashdec1": ("transformer", 1),
            "loophash": ("looped", 3),
        }
        clean = _clean_config(backbone)
        if clean is not None:
            self._init_clean(
                clean,
                in_channels,
                latent_channels,
                patch_size,
                embed_dim,
                num_heads,
                dropout,
                max_context,
            )
            return
        if backbone in hash_temporal:
            temporal_name, num_layers = hash_temporal[backbone]
        else:
            temporal_name = backbone
        self.temporal = build_temporal(temporal_name, embed_dim, num_heads, num_layers, dropout, max_context)
        if backbone in hash_temporal:
            from src.stloop import HashINRDecoder

            self.decoder = HashINRDecoder(embed_dim)
        else:
            self.decoder = UNETRDecoder(embed_dim, out_channels)
        self.future_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.hash_decode = backbone in hash_temporal

    def _init_clean(
        self,
        clean,
        in_channels,
        latent_channels,
        patch_size,
        embed_dim,
        num_heads,
        dropout,
        max_context,
    ):
        from src.backbones import build_temporal
        from src.stloop import HashINRDecoder, SpatialMixBlock, _STBlock

        encoder_name = clean["encoder"]
        if encoder_name == "3d":
            self.encoder = CrossFrameEncoder(in_channels, latent_channels)
            patch_channels = latent_channels
        elif encoder_name == "2d":
            self.encoder = FrameEncoder2d(in_channels, latent_channels)
            patch_channels = latent_channels
        elif encoder_name == "2d1d":
            self.encoder = FrameEncoder2d(in_channels, latent_channels)
            self.time_mix = CausalTimeMix(latent_channels)
            patch_channels = latent_channels
        elif encoder_name == "none":
            self.encoder = IdentityEncoder()
            patch_channels = in_channels
        else:
            raise ValueError(f"Unknown encoder {encoder_name!r}.")
        self.patch_size = clean.get("patch_size", patch_size)
        self.patch_embed = PatchEmbed(patch_channels, self.patch_size, embed_dim)
        self.future_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.hash_decode = True
        self.decoder = HashINRDecoder(embed_dim, **clean.get("hash", {}))
        if clean.get("spatial_deform"):
            self.spatial_mix = SpatialMixBlock(embed_dim, num_heads, max_context, dropout)
        if clean.get("st_deform"):
            self.st_blocks = nn.ModuleList(
                _STBlock(
                    embed_dim,
                    num_heads,
                    n_points=4,
                    max_context=max_context,
                    n_experts=1,
                    dropout=dropout,
                    use_experts=False,
                )
                for _ in range(clean["layers"])
            )
        else:
            self.temporal = build_temporal(
                "transformer",
                embed_dim,
                num_heads,
                clean["layers"],
                dropout,
                max_context,
            )

    def forward(self, x):
        # x: [batch, time, channel, height, width] -> [batch, time + 1, channel, height, width]
        if hasattr(self, "core"):
            image = self.core(x)
            self.aux_loss = self.core.aux_loss
            return image
        batch, time, _, height, width = x.shape
        feat = self.encoder(x)
        if hasattr(self, "time_mix"):
            feat = self.time_mix(feat)
        tokens = self.patch_embed(feat.reshape(batch * time, *feat.shape[2:]))
        n_patches, embed = tokens.shape[1:]
        h_patches = feat.shape[-2] // self.patch_size
        w_patches = feat.shape[-1] // self.patch_size
        if h_patches * w_patches != n_patches:
            raise RuntimeError("Patch grid does not match the encoder resolution.")

        if hasattr(self, "spatial_mix") or hasattr(self, "st_blocks"):
            grid = tokens.view(batch, time, h_patches, w_patches, embed)
            future = self.future_token.view(1, 1, 1, 1, embed).expand(batch, 1, h_patches, w_patches, embed)
            grid = torch.cat((grid, future), dim=1)
            if hasattr(self, "spatial_mix"):
                grid = self.spatial_mix(grid)
            if hasattr(self, "st_blocks"):
                passes = len(self.st_blocks)
                for step, block in enumerate(self.st_blocks):
                    depth = 0.0 if passes == 1 else step / (passes - 1)
                    grid = block(grid, depth)
                self.aux_loss = grid.new_zeros(())
                decoded = self.decoder(grid.reshape(batch * (time + 1), h_patches, w_patches, embed), height, width)
                if decoded.shape[-2:] != (height, width):
                    raise RuntimeError(
                        f"Decoder returned {tuple(decoded.shape[-2:])}, expected {(height, width)}."
                    )
                return decoded.view(batch, time + 1, *decoded.shape[1:])
            tokens = grid.permute(0, 2, 3, 1, 4).reshape(batch * n_patches, time + 1, embed)
        else:
            tokens = tokens.view(batch, time, n_patches, embed).permute(0, 2, 1, 3)
            tokens = tokens.reshape(batch * n_patches, time, embed)
            future = self.future_token.expand(batch * n_patches, -1, -1)
            tokens = torch.cat((tokens, future), dim=1)

        length = tokens.shape[1]
        mask = sliding_causal_mask(length, self.max_context, tokens.device, tokens.dtype)
        tokens = self.temporal(tokens, mask)
        self.aux_loss = self.temporal.aux_loss

        tokens = tokens.view(batch, n_patches, time + 1, embed).permute(0, 2, 3, 1)
        frames = tokens.reshape(batch * (time + 1), embed, h_patches, w_patches)
        if getattr(self, "hash_decode", False):
            decoded = self.decoder(frames.permute(0, 2, 3, 1), height, width)
        else:
            decoded = self.decoder(frames)
        if decoded.shape[-2:] != (height, width):
            raise RuntimeError(
                f"Decoder returned {tuple(decoded.shape[-2:])}, expected {(height, width)}."
            )
        return decoded.view(batch, time + 1, *decoded.shape[1:])


def _clean_config(backbone):
    """One-factor variants of the 2-layer hash stack. Missing keys keep the hashdec2 default."""
    table = {
        "enc2d": {"encoder": "2d", "layers": 2},
        "encpatch": {"encoder": "none", "layers": 2},
        "enc2d1d": {"encoder": "2d1d", "layers": 2},
        "hash_l3": {"encoder": "3d", "layers": 2, "hash": {"n_levels": 3}},
        "hash_l5": {"encoder": "3d", "layers": 2, "hash": {"n_levels": 5}},
        "hash_t14": {"encoder": "3d", "layers": 2, "hash": {"table_size": 2**14}},
        "hash_w256": {"encoder": "3d", "layers": 2, "hash": {"mlp_width": 256}},
        "hash_b2": {"encoder": "3d", "layers": 2, "hash": {"base_resolution": 2}},
        "hash_b8": {"encoder": "3d", "layers": 2, "hash": {"base_resolution": 8}},
        "hash_p2": {"encoder": "3d", "layers": 2, "patch_size": 2},
        "def_spatial": {"encoder": "3d", "layers": 2, "spatial_deform": True},
        "def_st": {"encoder": "3d", "layers": 2, "st_deform": True},
    }
    return table.get(backbone)
