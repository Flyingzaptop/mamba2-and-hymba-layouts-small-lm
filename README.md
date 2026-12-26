# Mamba-2 and Hymba layouts for small language models

A small, readable PyTorch setup for comparing three token mixers inside the same GPT-style
stack, at matched parameter counts:

| mixer       | what mixes tokens inside a block                                        |
|-------------|-------------------------------------------------------------------------|
| `attention` | causal multi-head self-attention with rotary position embeddings         |
| `mamba2`    | a Mamba-2 (SSD) state-space mixer, no attention at all                  |
| `hymba`     | attention heads and Mamba-2 heads in parallel on the same input, fused  |

Everything else (embedding, pre-norm residual blocks, RMSNorm, GELU MLP, tied output head,
training loop) is shared, so a difference between runs comes from the mixer and from how the
parameter budget is split between mixer and MLP.

No CUDA kernels are needed: the Mamba-2 scan is the chunked state-space-duality algorithm
written with `torch.einsum`, so it runs on CPU and on any GPU PyTorch supports.

## How the mechanism works

### Block

Every block is pre-norm:

```
x = x + Mixer(RMSNorm(x))
x = x + MLP(RMSNorm(x))
```

`LMConfig.mixer` is either one name used by every block, or a list with one name per block
(for example `("mamba2", "mamba2", "attention", "attention")`), which is how mixed layouts
such as "state-space layers at the bottom, attention at the top" are built.

### Mamba-2 mixer (`ssm_layouts/mamba2.py`)

One linear projection of the input gives a gate `z`, the SSM input `x`, the state
projections `B` and `C` (one group, shared by all heads) and one step size `dt` per head.
`x, B, C` pass a short causal depthwise convolution and SiLU. With `H` heads of size `P` and
state size `N`, each head runs the selective state-space recurrence

```
dt_t = softplus(dt_raw_t + dt_bias)          a_t = -exp(a_log) * dt_t   (scalar decay per head)
h_t  = exp(a_t) * h_{t-1} + (dt_t x_t) B_t^T        h_t is P x N
y_t  = h_t C_t + D * x_t
out  = W_out RMSNorm(y * silu(z))
```

Because the decay `exp(a_t)` is a scalar per head and step, the whole sequence map is a
masked matrix product (the "state-space duality" of Dao & Gu): for one head,

```
y = (L o (C B^T)) x,      L[i, j] = exp(a_{j+1} + ... + a_i) for j <= i, else 0
```

`ssd_chunked` (`ssm_layouts/ssd.py`) evaluates this in chunks of `chunk` steps:

1. inside each chunk, the quadratic masked product above (the diagonal blocks);
2. the state each chunk leaves behind, from its own inputs;
3. a short recurrence over chunk boundaries that carries those states forward;
4. the contribution of the carried-in state to every output of the next chunk.

The cost is linear in sequence length and quadratic only in the chunk size. `segsum` builds
the log-decay matrix with a masked cumulative sum. `ssd_recurrent` is the same map as an
explicit loop over time steps and is used by the tests as ground truth. Sequences whose
length is not a multiple of `chunk` are padded at the end with zero input and zero log
decay, which leaves every earlier output unchanged.

Initialisation follows the published defaults: `dt` log-uniform in `[0.001, 0.1]` (stored
as its inverse softplus in `dt_bias`), `A = -exp(a_log)` with `exp(a_log)` uniform in
`[1, 16]`, `D = 1`.

### Hymba-style mixer (`HymbaMixer` in `ssm_layouts/model.py`)

Attention heads and Mamba-2 heads read the same normalised input in parallel. Their outputs
are RMS-normalised, scaled by learned per-channel vectors and summed before one shared
output projection:

```
out = W_out ( beta_attn * norm(Attn(x)) + beta_ssm * norm(SSM(x)) )
```

The intent of the design is that attention gives exact recall over the context while the
state-space heads carry a compressed summary, inside every layer instead of in alternating
layers. This repository keeps only the parallel fusion; the meta tokens, cross-layer KV-cache
sharing and sliding-window attention of the Hymba paper are not implemented.

### Matching sizes (`ssm_layouts/params.py`)

A Mamba-2 mixer with `expand = 2` has more parameters than an attention mixer of the same
width, and the Hymba mixer contains both. To compare layouts at equal size,
`match_mlp_hidden` picks the MLP hidden width that brings a layout's non-embedding
parameter count closest to a target. The count is affine in the MLP width, so the solution
comes from two evaluations; models are built on the `meta` device, so nothing is allocated.

```bash
python -m ssm_layouts.params --dim 256 --layers 6 --target attention
```

prints the count of every mixer at the same MLP width and the MLP widths that match the
target layout. Other ways to match (fewer layers, smaller `expand`, smaller `d_state`) are
equally valid; change the config and count again.

## Code layout

```
ssm_layouts/ssd.py      segsum, chunked SSD scan, reference recurrence
ssm_layouts/mamba2.py   Mamba-2 mixer
ssm_layouts/model.py    LMConfig, attention, Hymba-style mixer, MLP, Block, SmallLM
ssm_layouts/params.py   parameter counts and MLP-width matching (also a CLI)
train.py                byte-level training on one UTF-8 text file
tests/test_layouts.py   SSD vs recurrence, causality of every mixer, size matching
```

## Requirements

Python 3.10+, `torch >= 2.4` (for `nn.RMSNorm`), `numpy`.

```bash
pip install -r requirements.txt
```

## Run on your own data

Any UTF-8 text file works; tokens are raw bytes (vocabulary 256), the last 10 % of the
file is the validation split, and validation loss is printed in bits per byte.

```bash
# the same budget for three layouts
python train.py --data my_text.txt --mixer attention               --out runs/attention
python train.py --data my_text.txt --mixer mamba2 --match attention --out runs/mamba2
python train.py --data my_text.txt --mixer hymba  --match attention --out runs/hymba
```

Useful options: `--dim`, `--layers`, `--heads`, `--mlp-hidden`, `--d-state`, `--expand`,
`--headdim`, `--chunk`, `--ctx`, `--batch`, `--steps`, `--lr`, `--device`. Each run writes
`log.jsonl` (train and validation bits per byte over steps) and `model.pt` (config and
weights) to `--out`, then prints a short sample.

Mixed layouts are one line of Python:

```python
from ssm_layouts.model import LMConfig, SmallLM

cfg = LMConfig(layers=6, mixer=("mamba2", "mamba2", "attention", "attention", "hymba", "hymba"))
model = SmallLM(cfg)
```

Tests:

```bash
python tests/test_layouts.py
```

Notes:

- `expand * dim` must be a multiple of `headdim`, and `dim / heads` must be even (rotary).
- The scan runs in float32 even under bf16 autocast. Memory of the intra-chunk step grows
  with `chunk^2 * heads`; lower `--chunk` if it is too large.
- `generate` recomputes the whole window for every new token (no recurrent-state cache).

## References

- Tri Dao, Albert Gu. *Transformers are SSMs: Generalized Models and Efficient Algorithms
  Through Structured State Space Duality.* ICML 2024. The chunked scan here follows the
  minimal SSD reference (`ssd_minimal`) released with that paper.
- Albert Gu, Tri Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* 2023.
- Xin Dong et al. *Hymba: A Hybrid-head Architecture for Small Language Models.* 2024.
- Jianlin Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* 2021.
- Biao Zhang, Rico Sennrich. *Root Mean Square Layer Normalization.* NeurIPS 2019.
- Alec Radford et al. *Language Models are Unsupervised Multitask Learners.* 2019 (GPT-2
  block layout and residual initialisation).
