"""Checks: chunked SSD equals the recurrence, every mixer is causal, size matching works.

Run with ``python tests/test_layouts.py`` (or pytest, if installed).
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssm_layouts.mamba2 import Mamba2  # noqa: E402
from ssm_layouts.model import MIXERS, LMConfig, SmallLM  # noqa: E402
from ssm_layouts.params import config_parameters, count_parameters, match_mlp_hidden, matched_configs  # noqa: E402
from ssm_layouts.ssd import segsum, ssd_chunked, ssd_recurrent  # noqa: E402

TINY = LMConfig(vocab=256, dim=32, layers=2, heads=2, ctx=40, d_state=8, headdim=16, chunk=8)


def _inputs(bs: int = 2, ln: int = 24, h: int = 3, p: int = 4, n: int = 5) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(bs, ln, h, p, generator=g, dtype=torch.float64)
    a = -torch.rand(bs, ln, h, generator=g, dtype=torch.float64)
    b = torch.randn(bs, ln, h, n, generator=g, dtype=torch.float64)
    c = torch.randn(bs, ln, h, n, generator=g, dtype=torch.float64)
    return x, a, b, c


def test_segsum_matches_definition() -> None:
    x = torch.randn(6, dtype=torch.float64)
    s = segsum(x)
    for i in range(6):
        for j in range(6):
            want = x[j + 1 : i + 1].sum() if j <= i else torch.tensor(float("-inf"), dtype=torch.float64)
            assert torch.allclose(s[i, j], want), (i, j)


def test_chunked_ssd_matches_recurrence() -> None:
    x, a, b, c = _inputs()
    ref = ssd_recurrent(x, a, b, c)
    for chunk in (1, 4, 8, 24):
        torch.testing.assert_close(ssd_chunked(x, a, b, c, chunk), ref, atol=1e-9, rtol=1e-9)


def test_mamba2_any_length_and_causal() -> None:
    torch.manual_seed(0)
    m = Mamba2(dim=32, d_state=8, headdim=16, chunk=8)
    x = torch.randn(2, 13, 32)  # not a multiple of the chunk
    y = m(x)
    assert y.shape == x.shape
    x2 = x.clone()
    x2[:, 9:] = torch.randn(2, 4, 32)
    torch.testing.assert_close(m(x2)[:, :9], y[:, :9])


def test_every_mixer_is_causal() -> None:
    for name in MIXERS:
        torch.manual_seed(0)
        model = SmallLM(dataclasses.replace(TINY, mixer=name)).eval()
        idx = torch.randint(0, 256, (2, 30))
        idx2 = idx.clone()
        idx2[:, 20:] = (idx2[:, 20:] + 1) % 256
        with torch.no_grad():
            torch.testing.assert_close(model(idx)[:, :20], model(idx2)[:, :20], msg=name)


def test_per_block_mixer_list_and_backward() -> None:
    cfg = dataclasses.replace(TINY, layers=3, mixer=("mamba2", "attention", "hymba"))
    model = SmallLM(cfg)
    assert [b.kind for b in model.blocks] == ["mamba2", "attention", "hymba"]
    idx = torch.randint(0, 256, (2, 17))
    model.loss(idx[:, :-1], idx[:, 1:]).backward()
    assert all(p.grad is not None for p in model.parameters())


def test_meta_count_equals_real_count() -> None:
    for name in MIXERS:
        cfg = dataclasses.replace(TINY, mixer=name)
        assert config_parameters(cfg) == count_parameters(SmallLM(cfg))


def test_matched_sizes_are_close() -> None:
    cfg = dataclasses.replace(TINY, dim=64, layers=3, heads=4)
    target = config_parameters(dataclasses.replace(cfg, mixer="attention"))
    per_unit = 2 * cfg.dim * cfg.layers  # parameters added by one MLP hidden unit in every block
    for name, c in matched_configs(cfg, "attention").items():
        assert abs(config_parameters(c) - target) <= 4 * per_unit, name
    assert match_mlp_hidden(dataclasses.replace(cfg, mixer="attention"), target) == cfg.hidden()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
