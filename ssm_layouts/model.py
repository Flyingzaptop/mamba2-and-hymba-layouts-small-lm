"""A minimal GPT-style language model whose token mixer is a plain argument.

Every block is pre-norm:  x = x + mixer(rmsnorm(x));  x = x + mlp(rmsnorm(x)).
Mixers:
  ``attention``  causal multi-head self-attention with rotary position embeddings
  ``mamba2``     Mamba-2 (SSD) state-space mixer, no attention
  ``hymba``      attention heads and Mamba-2 heads in parallel on the same input,
                 fused as  W_out (beta_a * norm(attn) + beta_m * norm(ssm))  (Dong et al. 2024)
``LMConfig.mixer`` is one name for all blocks or a sequence with one name per block.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812 - torch convention
from torch import nn

from ssm_layouts.mamba2 import Mamba2

MIXERS = ("attention", "mamba2", "hymba")


@dataclass
class LMConfig:
    """Model size and mixer choice. ``mlp_hidden = 0`` means ``4 * dim``."""

    vocab: int = 256
    dim: int = 256
    layers: int = 4
    heads: int = 4
    mlp_hidden: int = 0
    ctx: int = 256
    mixer: str | Sequence[str] = "attention"
    d_state: int = 64
    expand: int = 2
    headdim: int = 32
    chunk: int = 64
    rope_base: float = 10000.0

    def block_mixers(self) -> list[str]:
        """One validated mixer name per block."""
        names = [self.mixer] * self.layers if isinstance(self.mixer, str) else list(self.mixer)
        if len(names) != self.layers:
            raise ValueError(f"{len(names)} mixer names for {self.layers} layers")
        bad = [m for m in names if m not in MIXERS]
        if bad:
            raise ValueError(f"unknown mixer(s) {bad}; choose from {MIXERS}")
        return names

    def hidden(self) -> int:
        """MLP hidden width."""
        return self.mlp_hidden or 4 * self.dim


def rope_tables(ctx: int, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin tables (ctx, head_dim / 2) for rotary embeddings."""
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    ang = torch.outer(torch.arange(ctx, dtype=torch.float32), inv)
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (first half, second half) of the last dim; x (B, H, T, D)."""
    x1, x2 = x.float().chunk(2, dim=-1)
    c, s = cos[: x.size(2)], sin[: x.size(2)]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).type_as(x)


class CausalSelfAttention(nn.Module):
    """Multi-head causal attention; ``project_out=False`` returns the concatenated heads."""

    def __init__(self, cfg: LMConfig, project_out: bool = True) -> None:
        super().__init__()
        if cfg.dim % cfg.heads or (cfg.dim // cfg.heads) % 2:
            raise ValueError("dim must split into heads of even size")
        self.heads, self.head_dim = cfg.heads, cfg.dim // cfg.heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False) if project_out else None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """(B, T, dim) -> (B, T, dim)."""
        b, t, d = x.shape
        q, k, v = (z.view(b, t, self.heads, self.head_dim).transpose(1, 2) for z in self.qkv(x).split(d, dim=-1))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d)
        return self.out(y) if self.out is not None else y


class Mamba2Mixer(nn.Module):
    """``Mamba2`` with the common mixer signature."""

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.ssm = Mamba2(cfg.dim, cfg.d_state, cfg.expand, cfg.headdim, cfg.chunk)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """(B, T, dim) -> (B, T, dim); rotary tables unused."""
        return self.ssm(x)


class HymbaMixer(nn.Module):
    """Parallel attention + Mamba-2 heads on one input; outputs normalised, scaled, summed.

    Simplified from Hymba: each branch output is RMS-normalised (no gain), scaled by a learned
    per-channel vector and summed before one shared output projection. Meta tokens,
    cross-layer KV sharing and sliding-window attention of the paper are not included.
    """

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(cfg, project_out=False)
        self.ssm = Mamba2(cfg.dim, cfg.d_state, cfg.expand, cfg.headdim, cfg.chunk)
        self.norm_attn = nn.RMSNorm(cfg.dim, elementwise_affine=False)
        self.norm_ssm = nn.RMSNorm(cfg.dim, elementwise_affine=False)
        self.beta_attn = nn.Parameter(torch.ones(cfg.dim))
        self.beta_ssm = nn.Parameter(torch.ones(cfg.dim))
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """(B, T, dim) -> (B, T, dim)."""
        a = self.beta_attn * self.norm_attn(self.attn(x, cos, sin))
        m = self.beta_ssm * self.norm_ssm(self.ssm(x))
        out: torch.Tensor = self.out(a + m)
        return out


class MLP(nn.Module):
    """Two-layer GELU feed-forward."""

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.fc = nn.Linear(cfg.dim, cfg.hidden(), bias=False)
        self.out = nn.Linear(cfg.hidden(), cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, dim) -> (B, T, dim)."""
        out: torch.Tensor = self.out(F.gelu(self.fc(x)))
        return out


def build_mixer(cfg: LMConfig, name: str) -> nn.Module:
    """Mixer module by name."""
    if name == "attention":
        return CausalSelfAttention(cfg)
    if name == "mamba2":
        return Mamba2Mixer(cfg)
    if name == "hymba":
        return HymbaMixer(cfg)
    raise ValueError(f"unknown mixer {name!r}; choose from {MIXERS}")


class Block(nn.Module):
    """Pre-norm residual block: mixer then MLP."""

    def __init__(self, cfg: LMConfig, mixer: str) -> None:
        super().__init__()
        self.kind = mixer
        self.norm1 = nn.RMSNorm(cfg.dim)
        self.mixer = build_mixer(cfg, mixer)
        self.norm2 = nn.RMSNorm(cfg.dim)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """One residual block."""
        x = x + self.mixer(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class SmallLM(nn.Module):
    """Token embedding, blocks, final norm, tied output head."""

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg, m) for m in cfg.block_mixers())
        self.norm = nn.RMSNorm(cfg.dim)
        cos, sin = rope_tables(cfg.ctx, cfg.dim // cfg.heads, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():  # GPT-2 style: shrink residual writes by depth
            if name.endswith("mixer.out.weight") or name.endswith("mixer.ssm.out.weight") or name.endswith("mlp.out.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.layers))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Token ids (B, T) with T <= ctx -> logits (B, T, vocab)."""
        if idx.size(1) > self.cfg.ctx:
            raise ValueError(f"sequence of {idx.size(1)} tokens exceeds ctx {self.cfg.ctx}")
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        return F.linear(self.norm(x), self.embed.weight)

    def loss(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Mean next-token cross entropy (nats)."""
        logits = self(idx)
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, new_tokens: int, temperature: float = 1.0, top_k: int = 0) -> torch.Tensor:
        """Sample ``new_tokens`` tokens (no cache: the window is recomputed every step)."""
        for _ in range(new_tokens):
            logits = self(idx[:, -self.cfg.ctx :])[:, -1].float() / max(temperature, 1e-6)
            if top_k:
                kth = torch.topk(logits, top_k).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, dim=-1), 1)], dim=1)
        return idx
