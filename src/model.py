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
    """Additive mask. Each token sees itself and at most ``window`` past tokens."""
    index = torch.arange(length, device=device)
    blocked = (index[None, :] > index[:, None]) | (index[None, :] < (index[:, None] - window))
    mask = torch.zeros(length, length, device=device, dtype=dtype)
    return mask.masked_fill(blocked, torch.finfo(dtype).min)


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
        from src.backbones import build_temporal

        self.patch_size = patch_size
        self.max_context = max_context
        self.backbone = backbone
        self.encoder = CrossFrameEncoder(in_channels, latent_channels)
        self.patch_embed = PatchEmbed(latent_channels, patch_size, embed_dim)
        self.temporal = build_temporal(backbone, embed_dim, num_heads, num_layers, dropout, max_context)
        self.decoder = UNETRDecoder(embed_dim, out_channels)
        self.future_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.aux_loss = None

    def forward(self, x):
        # x: [batch, time, channel, height, width] -> [batch, time + 1, channel, height, width]
        batch, time, _, height, width = x.shape
        feat = self.encoder(x)
        tokens = self.patch_embed(feat.reshape(batch * time, *feat.shape[2:]))
        n_patches, embed = tokens.shape[1:]
        h_patches = feat.shape[-2] // self.patch_size
        w_patches = feat.shape[-1] // self.patch_size
        if h_patches * w_patches != n_patches:
            raise RuntimeError("Patch grid does not match the encoder resolution.")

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
        decoded = self.decoder(frames)
        if decoded.shape[-2:] != (height, width):
            raise RuntimeError(
                f"Decoder returned {tuple(decoded.shape[-2:])}, expected {(height, width)}."
            )
        return decoded.view(batch, time + 1, *decoded.shape[1:])
