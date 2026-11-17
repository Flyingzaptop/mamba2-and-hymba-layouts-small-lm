"""Mamba-2 token mixer (Dao & Gu 2024) on top of the plain-PyTorch SSD scan.

One input projection gives the gate ``z``, the SSM input ``x``, the state projections
``B`` and ``C`` (one group shared by all heads) and one ``dt`` per head. ``x, B, C`` pass
a short causal depthwise convolution and SiLU. Per head:

    dt = softplus(dt_raw + dt_bias),   a = -exp(a_log) * dt
    y  = SSD(x * dt, a, B, C) + D * x
    out = W_out RMSNorm(y * silu(z))

The scan runs in float32 whatever the autocast dtype.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812 - torch convention
from torch import nn

from ssm_layouts.ssd import ssd_chunked


class Mamba2(nn.Module):
    """Causal Mamba-2 mixer: (batch, length, dim) -> (batch, length, dim)."""

    def __init__(
        self,
        dim: int,
        d_state: int = 64,
        expand: int = 2,
        headdim: int = 32,
        chunk: int = 64,
        d_conv: int = 4,
        dt_min: float = 1e-3,
        dt_max: float = 0.1,
        a_range: tuple[float, float] = (1.0, 16.0),
    ) -> None:
        super().__init__()
        self.inner = expand * dim
        if self.inner % headdim:
            raise ValueError(f"expand * dim = {self.inner} is not a multiple of headdim {headdim}")
        self.n, self.headdim, self.chunk, self.d_conv = d_state, headdim, chunk, d_conv
        self.nheads = self.inner // headdim
        conv_dim = self.inner + 2 * self.n
        self.in_proj = nn.Linear(dim, 2 * self.inner + 2 * self.n + self.nheads, bias=False)
        self.conv = nn.Conv1d(conv_dim, conv_dim, d_conv, groups=conv_dim, bias=True)
        # dt log-uniform in [dt_min, dt_max]; dt_bias stores its inverse softplus
        dt = torch.exp(torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.a_log = nn.Parameter(torch.log(torch.empty(self.nheads).uniform_(*a_range)))
        self.d = nn.Parameter(torch.ones(self.nheads))
        self.norm = nn.RMSNorm(self.inner)
        self.out = nn.Linear(self.inner, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix along the sequence; any length (padded inside to a multiple of ``chunk``)."""
        bs, ln, _ = x.shape
        z, xbc, dt = self.in_proj(x).split((self.inner, self.inner + 2 * self.n, self.nheads), dim=-1)
        xbc = self.conv(F.pad(xbc.transpose(1, 2), (self.d_conv - 1, 0))).transpose(1, 2)
        xs, b, c = F.silu(xbc).split((self.inner, self.n, self.n), dim=-1)
        dt = F.softplus(dt.float() + self.dt_bias)  # (B, L, H)
        a = -torch.exp(self.a_log.float()) * dt
        xh = xs.float().view(bs, ln, self.nheads, self.headdim)
        bh = b.float()[:, :, None, :].expand(bs, ln, self.nheads, self.n)
        ch = c.float()[:, :, None, :].expand(bs, ln, self.nheads, self.n)
        xin = xh * dt[..., None]
        pad = (-ln) % self.chunk
        if pad:  # zero input and zero log decay at the end: earlier outputs are unchanged
            xin, bh, ch = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (xin, bh, ch))
            a = F.pad(a, (0, 0, 0, pad))
        y = ssd_chunked(xin, a, bh, ch, self.chunk)[:, :ln]
        y = y + self.d[:, None] * xh
        y = y.reshape(bs, ln, self.inner).type_as(x)
        out: torch.Tensor = self.out(self.norm(y * F.silu(z)))
        return out
