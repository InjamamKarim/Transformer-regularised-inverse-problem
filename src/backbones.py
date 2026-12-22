"""Drop-in temporal backbones for the same next-frame predictor.

`transformer` is the causal baseline. `looped` reuses one block for several
passes. `moe` keeps that attention block and replaces the feed-forward layer
with a top-k mixture of experts. `ssm` is a Llama-style block: RMSNorm and
SwiGLU around a causal selective state-space mixer. `stdeform` is not a
temporal stack: it replaces the whole predictor with a deformable loop and
a hash-grid decoder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import MultiHeadAttentionRope, TemporalBlock

BACKBONES = (
    "transformer",
    "looped",
    "moe",
    "ssm",
    "stdeform",
    "st_noexpert",
    "st_noloop",
    "st_unetr",
    "st_conv",
    "hashdec",
    "hashdec2",
    "hashdec1",
    "loophash",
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


class _Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self._aux = None

    @property
    def aux_loss(self):
        return self._aux


class TransformerStack(_Stack):
    def __init__(self, embed_dim, num_heads, num_layers, dropout, max_context):
        super().__init__()
        del max_context
        self.blocks = nn.ModuleList(
            TemporalBlock(embed_dim, num_heads, dropout) for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens, attn_mask):
        for block in self.blocks:
            tokens = block(tokens, attn_mask)
        self._aux = tokens.new_zeros(())
        return self.norm(tokens)


class LoopedTransformer(_Stack):
    """One shared transformer block, applied ``n_loops`` times."""

    def __init__(self, embed_dim, num_heads, num_layers, dropout, max_context, n_loops=4):
        super().__init__()
        del max_context, num_layers
        self.n_loops = n_loops
        self.block = TemporalBlock(embed_dim, num_heads, dropout)
        self.loop_embed = nn.Parameter(torch.zeros(n_loops, embed_dim))
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens, attn_mask):
        hidden = tokens
        for loop in range(self.n_loops):
            # Add the original tokens back so repeated passes keep the observed frames.
            hidden = self.block(hidden + self.loop_embed[loop], attn_mask) + tokens
        self._aux = tokens.new_zeros(())
        return self.norm(hidden)


class _Expert(nn.Module):
    def __init__(self, embed_dim, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens):
        return self.net(tokens)


class _MixtureOfExperts(nn.Module):
    def __init__(self, embed_dim, n_experts, top_k, dropout):
        super().__init__()
        if top_k > n_experts:
            raise ValueError("top_k cannot exceed the number of experts.")
        self.n_experts = n_experts
        self.top_k = top_k
        hidden = 2 * embed_dim
        self.router = nn.Linear(embed_dim, n_experts)
        self.experts = nn.ModuleList(_Expert(embed_dim, hidden, dropout) for _ in range(n_experts))
        self._aux = None

    def forward(self, tokens):
        # tokens: [batch, length, embed]
        probs = torch.softmax(self.router(tokens), dim=-1)
        top_val, top_idx = torch.topk(probs, self.top_k, dim=-1)
        top_val = top_val / top_val.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        expert_out = torch.stack([expert(tokens) for expert in self.experts], dim=2)
        index = top_idx.unsqueeze(-1).expand(*top_idx.shape, tokens.shape[-1])
        selected = torch.gather(expert_out, 2, index)
        mixed = (selected * top_val.unsqueeze(-1)).sum(dim=2)

        importance = probs.mean(dim=(0, 1))
        load = tokens.new_zeros(self.n_experts)
        ones = torch.ones(top_idx.numel(), device=tokens.device, dtype=tokens.dtype)
        load.scatter_add_(0, top_idx.reshape(-1), ones)
        load = load / top_idx.numel()
        self._aux = self.n_experts * (importance * load).sum()
        return mixed


class MoEBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout, n_experts, top_k):
        super().__init__()
        self.attn = MultiHeadAttentionRope(embed_dim, num_heads, dropout)
        self.dropout_attn = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.moe = _MixtureOfExperts(embed_dim, n_experts, top_k, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, tokens, attn_mask):
        attn, _ = self.attn(tokens, tokens, tokens, attn_mask=attn_mask)
        tokens = self.norm1(tokens + self.dropout_attn(attn))
        tokens = self.norm2(tokens + self.moe(tokens))
        return tokens


class MoETransformer(_Stack):
    def __init__(self, embed_dim, num_heads, num_layers, dropout, max_context, n_experts=4, top_k=2):
        super().__init__()
        del max_context
        self.blocks = nn.ModuleList(
            MoEBlock(embed_dim, num_heads, dropout, n_experts, top_k) for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens, attn_mask):
        aux = None
        for block in self.blocks:
            tokens = block(tokens, attn_mask)
            aux = block.moe._aux if aux is None else aux + block.moe._aux
        self._aux = aux
        return self.norm(tokens)


class _RMSNorm(nn.Module):
    def __init__(self, embed_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(embed_dim))

    def forward(self, tokens):
        scale = tokens.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return self.weight * tokens * scale


class _SwiGLU(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        hidden = 2 * embed_dim
        self.gate = nn.Linear(embed_dim, hidden, bias=False)
        self.up = nn.Linear(embed_dim, hidden, bias=False)
        self.down = nn.Linear(hidden, embed_dim, bias=False)

    def forward(self, tokens):
        return self.down(F.silu(self.gate(tokens)) * self.up(tokens))


class _SelectiveSSM(nn.Module):
    """Causal selective scan. Each step uses at most ``max_context`` past tokens."""

    def __init__(self, embed_dim, d_state, max_context):
        super().__init__()
        self.d_state = d_state
        self.max_context = max_context
        self.in_proj = nn.Linear(embed_dim, 2 * embed_dim, bias=False)
        self.conv = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=0, groups=embed_dim)
        self.dt_proj = nn.Linear(embed_dim, embed_dim)
        self.b_proj = nn.Linear(embed_dim, d_state, bias=False)
        self.c_proj = nn.Linear(embed_dim, d_state, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.log_A = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(embed_dim, 1))
        self.skip = nn.Parameter(torch.ones(embed_dim))
        # softplus(bias) ≈ 0.01 so the state does not decay in one step.
        nn.init.constant_(self.dt_proj.bias, -4.6)

    def forward(self, tokens):
        batch, length, _ = tokens.shape
        hidden, gate = self.in_proj(tokens).chunk(2, dim=-1)
        shifted = F.pad(hidden.transpose(1, 2), (2, 0))
        hidden = F.silu(self.conv(shifted).transpose(1, 2))
        delta = F.softplus(self.dt_proj(tokens))
        input_B = self.b_proj(tokens)
        input_C = self.c_proj(tokens)
        decay = -torch.exp(self.log_A)
        outputs = []
        for time in range(length):
            start = max(0, time - self.max_context)
            state = tokens.new_zeros(batch, hidden.shape[-1], self.d_state)
            for step in range(start, time + 1):
                discrete_A = torch.exp(delta[:, step, :, None] * decay[None])
                discrete_B = delta[:, step, :, None] * input_B[:, step, None, :]
                state = discrete_A * state + discrete_B * hidden[:, step, :, None]
            read = (state * input_C[:, time, None, :]).sum(dim=-1)
            outputs.append(read + self.skip * hidden[:, time])
        scanned = torch.stack(outputs, dim=1)
        return self.out_proj(scanned * F.silu(gate))


class LlamaSSMBlock(nn.Module):
    def __init__(self, embed_dim, d_state, max_context):
        super().__init__()
        self.norm1 = _RMSNorm(embed_dim)
        self.ssm = _SelectiveSSM(embed_dim, d_state, max_context)
        self.norm2 = _RMSNorm(embed_dim)
        self.mlp = _SwiGLU(embed_dim)

    def forward(self, tokens, attn_mask):
        del attn_mask
        tokens = tokens + self.ssm(self.norm1(tokens))
        return tokens + self.mlp(self.norm2(tokens))


class LlamaSSMStack(_Stack):
    def __init__(self, embed_dim, num_heads, num_layers, dropout, max_context, d_state=16):
        super().__init__()
        del num_heads, dropout
        self.blocks = nn.ModuleList(
            LlamaSSMBlock(embed_dim, d_state, max_context) for _ in range(num_layers)
        )
        self.norm = _RMSNorm(embed_dim)

    def forward(self, tokens, attn_mask):
        for block in self.blocks:
            tokens = block(tokens, attn_mask)
        self._aux = tokens.new_zeros(())
        return self.norm(tokens)


def build_temporal(backbone, embed_dim, num_heads, num_layers, dropout, max_context):
    if backbone == "transformer":
        return TransformerStack(embed_dim, num_heads, num_layers, dropout, max_context)
    if backbone == "looped":
        return LoopedTransformer(embed_dim, num_heads, num_layers, dropout, max_context)
    if backbone == "moe":
        return MoETransformer(embed_dim, num_heads, num_layers, dropout, max_context)
    if backbone == "ssm":
        return LlamaSSMStack(embed_dim, num_heads, num_layers, dropout, max_context)
    if backbone in (
        "stdeform",
        "st_noexpert",
        "st_noloop",
        "st_unetr",
        "st_conv",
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
    ):
        raise ValueError(f"{backbone} replaces the whole predictor, not only the temporal stack.")
    raise ValueError(f"Unknown backbone {backbone!r}. Choose one of {BACKBONES}.")
