"""Mamba-2 state-space duality (SSD) in plain PyTorch.

``ssd_chunked`` follows the minimal reference algorithm (``ssd_minimal``) published with
Dao & Gu (2024), "Transformers are SSMs". ``ssd_recurrent`` is the same map written as a
slow step-by-step recurrence; it exists as ground truth for the tests.

Shapes (one group of B/C shared by all heads is passed already broadcast to heads):
    x (batch, length, heads, headdim)   input per head, already multiplied by dt
    a (batch, length, heads)            log decay per step, a = A * dt <= 0
    b, c (batch, length, heads, state)  input and output projections of the state
Recurrence per head:
    h_t = exp(a_t) * h_{t-1} + x_t b_t^T      (headdim x state)
    y_t = h_t c_t
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812 - torch convention


def segsum(x: torch.Tensor) -> torch.Tensor:
    """Segment sums: x (..., T) -> (..., T, T).

    ``out[..., i, j] = x[..., j+1] + ... + x[..., i]`` for ``j <= i`` (0 on the diagonal) and
    ``-inf`` above the diagonal, so ``exp(out)`` is the causal decay matrix between steps.
    Built by a masked cumulative sum, which avoids subtracting large cumulative sums.
    """
    t = x.size(-1)
    x = x[..., None].expand(*x.shape, t)
    below = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), -1)
    x = x.masked_fill(~below, 0)
    s = torch.cumsum(x, dim=-2)
    keep = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), 0)
    return s.masked_fill(~keep, float("-inf"))


def ssd_chunked(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, chunk: int
) -> torch.Tensor:
    """Chunked SSD scan; ``length`` must be a multiple of ``chunk``. Returns y like ``x``.

    Inside a chunk the output is a masked, attention-like product (quadratic in ``chunk``);
    between chunks only the final state of each chunk is passed on (linear in length).
    """
    bs, ln, h, p = x.shape
    if ln % chunk:
        raise ValueError(f"length {ln} is not a multiple of chunk {chunk}")
    nc = ln // chunk
    x, b, c = (z.reshape(bs, nc, chunk, *z.shape[2:]) for z in (x, b, c))
    a = a.reshape(bs, nc, chunk, h).permute(0, 3, 1, 2)  # (B, H, C, l)
    a_cum = torch.cumsum(a, dim=-1)
    # 1. outputs from inputs of the same chunk (the "diagonal blocks")
    decay_in = torch.exp(segsum(a))  # (B, H, C, l, l)
    y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", c, b, decay_in, x)
    # 2. state at the end of every chunk, from that chunk's inputs only
    decay_to_end = torch.exp(a_cum[..., -1:] - a_cum)  # (B, H, C, l)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", b, decay_to_end, x)
    # 3. pass states across chunks (a small recurrence over chunk boundaries)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunks = torch.exp(segsum(F.pad(a_cum[..., -1], (1, 0))))  # (B, H, C+1, C+1)
    states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunks, states)[:, :-1]
    # 4. outputs from the state carried into each chunk (the "off-diagonal blocks")
    y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", c, states, torch.exp(a_cum))
    return (y_diag + y_off).reshape(bs, ln, h, p)


def ssd_recurrent(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """The same map as ``ssd_chunked``, one time step at a time (slow, for testing)."""
    bs, ln, h, p = x.shape
    state = x.new_zeros(bs, h, p, b.size(-1))
    ys = []
    for t in range(ln):
        state = torch.exp(a[:, t])[..., None, None] * state
        state = state + x[:, t, :, :, None] * b[:, t, :, None, :]
        ys.append(torch.einsum("bhpn,bhn->bhp", state, c[:, t]))
    return torch.stack(ys, dim=1)
