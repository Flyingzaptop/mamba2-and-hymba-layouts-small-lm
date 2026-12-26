"""Train a small byte-level language model on one UTF-8 text file.

    python train.py --data my_text.txt --mixer mamba2 --steps 2000 --out runs/mamba2
    python train.py --data my_text.txt --mixer hymba --match attention --out runs/hymba

Tokens are raw UTF-8 bytes (vocabulary 256). The last ``--val-frac`` of the file is held out.
Validation loss is reported in bits per byte. ``--match NAME`` sets the MLP width so the model
has as many non-embedding parameters as the ``NAME`` layout at the given ``--mlp-hidden``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ssm_layouts.model import MIXERS, LMConfig, SmallLM
from ssm_layouts.params import config_parameters, count_parameters, match_mlp_hidden


class ByteTokenizer:
    """UTF-8 bytes as tokens 0..255."""

    vocab = 256

    @staticmethod
    def encode(text: str) -> list[int]:
        """Text -> byte values."""
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(ids: list[int]) -> str:
        """Byte values -> text (invalid sequences replaced)."""
        return bytes(ids).decode("utf-8", errors="replace")


def load_bytes(path: Path, val_frac: float) -> tuple[torch.Tensor, torch.Tensor]:
    """File bytes split into (train, validation) uint8 tensors; the text must be UTF-8."""
    raw = path.read_bytes()
    raw.decode("utf-8")  # fail early on a file that is not UTF-8
    data = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())
    cut = int(len(data) * (1 - val_frac))
    return data[:cut], data[cut:]


def batch(data: torch.Tensor, size: int, ctx: int, gen: torch.Generator, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows of ``ctx + 1`` bytes -> (inputs, next-byte targets)."""
    if len(data) <= ctx + 1:
        raise ValueError(f"split of {len(data)} bytes is too short for ctx {ctx}")
    start = torch.randint(0, len(data) - ctx - 1, (size,), generator=gen)
    rows = torch.stack([data[s : s + ctx + 1] for s in start.tolist()]).long()
    return rows[:, :-1].to(device), rows[:, 1:].to(device)


@torch.no_grad()
def evaluate(model: SmallLM, data: torch.Tensor, args: argparse.Namespace, device: str) -> float:
    """Mean validation loss over ``--eval-batches`` fixed random batches, in bits per byte."""
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    total = 0.0
    for _ in range(args.eval_batches):
        x, y = batch(data, args.batch, args.ctx, gen, device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            total += float(model.loss(x, y))
    model.train()
    return total / args.eval_batches / math.log(2)


def lr_at(step: int, args: argparse.Namespace) -> float:
    """Linear warm-up, then cosine decay to 10 % of the peak."""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def build_config(args: argparse.Namespace) -> LMConfig:
    """Config from the command line, with the MLP width matched when ``--match`` is given."""
    cfg = LMConfig(vocab=ByteTokenizer.vocab, dim=args.dim, layers=args.layers, heads=args.heads,
                   mlp_hidden=args.mlp_hidden, ctx=args.ctx, mixer=args.mixer, d_state=args.d_state,
                   expand=args.expand, headdim=args.headdim, chunk=args.chunk)
    if args.match:
        target = config_parameters(dataclasses.replace(cfg, mixer=args.match))
        cfg = dataclasses.replace(cfg, mlp_hidden=match_mlp_hidden(cfg, target))
    return cfg


def main() -> None:
    """Train, evaluate, save ``model.pt`` and ``log.jsonl`` under ``--out``, print a sample."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="UTF-8 text file")
    ap.add_argument("--out", type=Path, default=Path("runs/default"))
    ap.add_argument("--mixer", choices=MIXERS, default="attention")
    ap.add_argument("--match", choices=MIXERS, default=None, help="match this layout's parameter count")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--mlp-hidden", type=int, default=0, help="0 = 4 * dim")
    ap.add_argument("--d-state", type=int, default=64)
    ap.add_argument("--expand", type=int, default=2)
    ap.add_argument("--headdim", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--sample", type=int, default=200, help="bytes to sample at the end (0 = none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, ...")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.manual_seed(args.seed)
    train, val = load_bytes(args.data, args.val_frac)
    cfg = build_config(args)
    model = SmallLM(cfg).to(device)
    print(f"mixer={args.mixer} mlp_hidden={cfg.hidden()} non-embedding params={count_parameters(model):,} "
          f"train={len(train):,} B val={len(val):,} B device={device}")
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": other, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "log.jsonl").open("w", encoding="utf-8")
    gen = torch.Generator().manual_seed(args.seed)
    t0 = time.time()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        x, y = batch(train, args.batch, args.ctx, gen, device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            loss = model.loss(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last = step == args.steps - 1
        if step % args.eval_every == 0 or last:
            row = {"step": step, "train_bpb": loss.item() / math.log(2), "val_bpb": evaluate(model, val, args, device),
                   "lr": lr_at(step, args), "seconds": round(time.time() - t0, 1)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"step {step:6d}  train {row['train_bpb']:.4f}  val {row['val_bpb']:.4f} bpb  {row['seconds']:.0f}s")
    log.close()
    torch.save({"config": dataclasses.asdict(cfg), "model": model.state_dict()}, args.out / "model.pt")
    if args.sample:
        model.eval()
        prompt = torch.tensor([ByteTokenizer.encode("\n")], device=device)
        out = model.generate(prompt, args.sample, temperature=0.8, top_k=50)[0].tolist()
        enc = sys.stdout.encoding or "utf-8"
        print("--- sample ---\n" + ByteTokenizer.decode(out).encode(enc, errors="replace").decode(enc))


if __name__ == "__main__":
    main()
