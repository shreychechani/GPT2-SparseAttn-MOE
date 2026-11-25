# `config.py` explained

**Goal:** one file that fully defines every run, so runs can only differ where we *chose* a difference.

## `ModelConfig` (architecture)
`@dataclass(frozen=True)`: fields with types and defaults. *Frozen* means read-only after creation: `m.n_layer = 12` raises `FrozenInstanceError` (we tested this).

| Field | Value | Meaning |
|---|---|---|
| `vocab_size` | 50257 | rows in the embedding table. Must equal the tokenizer's vocab |
| `block_size` | 256 | context length T (training length). With RoPE it doesn't affect the parameter count |
| `n_layer` | 6 | transformer blocks stacked |
| `n_head` | 6 | attention heads. `head_dim = 384/6 = 64` |
| `n_embd` | 384 | d_model, the width of every token vector |
| `dropout` | 0.0 | off, because each token is seen ~once (little overfitting risk) |
| `bias` | True | GPT-2 style biases in Linear and LayerNorm |
| `rope_base` | 10000 | RoPE: slowest rotation speed ≈ 1/10000 rad per token (Step 4a) |
| `attn_type` | `"dense"` | `"sliding"` (run B/C) or `"dsa"` (run D) |
| `attn_block`, `window_blocks`, `n_global` | 64, 2, 0 | block-sparse sliding window settings (Step 8) |
| `dsa_*` | 64, 4, 32 | DSA indexer settings (Step 12) |
| `use_moe` … `aux_loss_coef` | | MoE settings (Step 10). `moe_every=2` → blocks 1, 3, 5 use MoE |

## `TrainConfig` (optimization + system)
- **Tokens per optimizer step** = `batch_size × block_size × grad_accum` = 32 × 256 × 8 = **65,536** (was 64 × 4, which ran out of memory on the T4). One pass over ~331M tokens ≈ **5,050 steps**.
- `max_iters=None` means one full pass (computed in `train.py` from `meta.json`).
- AdamW settings (`lr`, `betas`, `weight_decay`), warmup + cosine schedule, and `grad_clip` are all explained in Step 5.
- `eval_interval`, `ckpt_interval`: how often to measure val loss and save. Checkpoints protect against Kaggle session cut-offs.
- `device="auto"` → CUDA on Kaggle, CPU locally. `dtype="float16"` because the T4 has no bf16 support.

## `RUNS` and `get_config`
```python
"B": (replace(_A, attn_type="sliding"), _TRAIN)
```
`dataclasses.replace(obj, field=value)` makes a copy with one field changed. Each run is visibly "A plus one change". `toy` shrinks everything for CPU smoke tests but keeps `vocab_size` (the data dictates it). `get_config("Z")` gives a clear error listing the valid names.

## `estimate_params(m)`, the hand count as code
- `b = int(m.bias)` turns every `b * ...` term on or off.
- LayerNorm: `2d` (scale + shift). Attention: `d·3d + 3d` (q, k, v in one matrix) plus `d·d + d` (output). MLP: `d·4d + 4d` plus `4d·d + d`.
- Per block = **12d² + 13d** = 1,774,464 for d = 384.
- MoE blocks (`i % 2 == 1`): `n_experts` copies of the expert MLP plus a router `d × n_experts`. *Active* counts only `top_k` experts.
- Embeddings: `V·d`, plus the final LayerNorm. Positions add **0** (RoPE has no table), and the LM head adds **0** (weight tying).

**Expert width (Step 10b):** run C (top-2) uses `expert_hidden_mult=2`, so each expert is half as wide as a normal MLP. 2 half experts = 1 normal MLP, so the compute per token is the same as A. C_k1 (top-1) keeps full width: 1 x full = 1 normal MLP. `toy_moe` is a CPU-sized version of C.

Output of `python config.py`:
```
run     attn       MoE   total params   active/token
A       dense        -     29,946,240     29,946,240
B       sliding      -     29,946,240     29,946,240
C       sliding    k=2     33,497,856     29,952,000
C_k1    sliding    k=1     40,584,960     29,950,848
D       dsa        k=2     33,497,856     29,952,000   (+ indexer, not counted yet)
toy     dense        -      3,316,544      3,316,544
toy_moe sliding    k=2      3,350,016      3,316,864
```
