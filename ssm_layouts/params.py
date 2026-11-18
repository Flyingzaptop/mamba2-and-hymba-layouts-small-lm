"""Parameter counts, and MLP widths that give different layouts the same size.

Models are built on the ``meta`` device, so counting allocates no weights.

    python -m ssm_layouts.params --dim 256 --layers 6 --target attention
"""

from __future__ import annotations

import argparse
import dataclasses

import torch
from torch import nn

from ssm_layouts.model import MIXERS, LMConfig, SmallLM


def count_parameters(model: nn.Module, non_embedding: bool = True) -> int:
    """Trainable parameters; the (tied) token embedding is left out when ``non_embedding``."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if non_embedding and isinstance(model, SmallLM):
        total -= model.embed.weight.numel()
    return total


def breakdown(model: SmallLM) -> dict[str, int]:
    """Parameters per part: embedding, mixers, mlps, norms."""
    parts = {"embedding": model.embed.weight.numel(), "mixers": 0, "mlps": 0, "norms": model.norm.weight.numel()}
    for block in model.blocks:
        parts["mixers"] += sum(p.numel() for p in block.mixer.parameters())
        parts["mlps"] += sum(p.numel() for p in block.mlp.parameters())
        parts["norms"] += block.norm1.weight.numel() + block.norm2.weight.numel()
    return parts


def config_parameters(cfg: LMConfig, non_embedding: bool = True) -> int:
    """``count_parameters`` of the model a config describes, without allocating it."""
    with torch.device("meta"):
        model = SmallLM(cfg)
    return count_parameters(model, non_embedding)


def match_mlp_hidden(cfg: LMConfig, target: int, multiple: int = 8) -> int:
    """MLP hidden width (a multiple of ``multiple``) whose non-embedding count is closest to ``target``.

    The count is affine in the hidden width, so two evaluations give the exact slope.
    """
    lo, hi = multiple, 2 * multiple
    p_lo = config_parameters(dataclasses.replace(cfg, mlp_hidden=lo))
    p_hi = config_parameters(dataclasses.replace(cfg, mlp_hidden=hi))
    slope = (p_hi - p_lo) / (hi - lo)
    width = lo + (target - p_lo) / slope
    best = max(multiple, int(round(width / multiple)) * multiple)
    if best == multiple and target < p_lo:
        raise ValueError(f"target {target} is below the smallest model of this layout ({p_lo})")
    return best


def matched_configs(cfg: LMConfig, target_mixer: str = "attention", multiple: int = 8) -> dict[str, LMConfig]:
    """One config per mixer, each with the MLP width that matches ``target_mixer`` at ``cfg``'s width."""
    target = config_parameters(dataclasses.replace(cfg, mixer=target_mixer))
    out = {}
    for name in MIXERS:
        c = dataclasses.replace(cfg, mixer=name)
        out[name] = c if name == target_mixer else dataclasses.replace(c, mlp_hidden=match_mlp_hidden(c, target, multiple))
    return out


def main() -> None:
    """Print counts for every mixer at one MLP width and at the matched widths."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--mlp-hidden", type=int, default=0)
    ap.add_argument("--d-state", type=int, default=64)
    ap.add_argument("--expand", type=int, default=2)
    ap.add_argument("--headdim", type=int, default=32)
    ap.add_argument("--target", choices=MIXERS, default="attention")
    a = ap.parse_args()
    cfg = LMConfig(dim=a.dim, layers=a.layers, heads=a.heads, mlp_hidden=a.mlp_hidden,
                   d_state=a.d_state, expand=a.expand, headdim=a.headdim)
    print(f"{'mixer':10s} {'mlp_hidden':>10s} {'non-embedding':>14s}   (same MLP width)")
    for name in MIXERS:
        c = dataclasses.replace(cfg, mixer=name)
        print(f"{name:10s} {c.hidden():10d} {config_parameters(c):14,d}")
    print(f"\nmatched to {a.target}:")
    for name, c in matched_configs(cfg, a.target).items():
        print(f"{name:10s} {c.hidden():10d} {config_parameters(c):14,d}")


if __name__ == "__main__":
    main()
