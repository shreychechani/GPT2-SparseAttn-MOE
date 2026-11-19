# `train_gpt2.py` explained: sliding-window attention (Step 8)

The MLP / Block / GPT / `generate` parts are your own code from Step 4. This page covers the attention pieces added in Step 8, plus `benchmark.py`.
Settings come from `config.py`: `attn_block = 64`, `window_blocks = 2`, `n_global = 0`. Shapes: B batch, nh heads (6), T length, hd head dim (64), nb number of blocks.

---

## The pattern
Each query sees **its own block and the previous block**, causally. For T=8, block=2, window=2 (row = query, `#` = can look):
```
#.......
##......
###.....
####....
..###...
..####..
....###.
....####
```
A query sees between 65 and 128 keys (at block 64), never the whole past. With `n_global = 1`, column 0 lights up in every row.

## `window_mask(T, block, window, n_global)`
`near = (j // block) >= (i // block) - (window - 1)` is true when key j is in query i's block or one of the `window-1` blocks before it. Combined with `j <= i` (causal) and optionally `j < n_global`. It returns a full `(T, T)` bool matrix, so it's **only for the reference and the benchmark's key count**.

## `sliding_window_reference`: the slow, obviously correct version
Same as the dense reference from Step 4b, with `window_mask` instead of `tril`. It still computes all T×T scores and throws most of them away, so it **saves nothing**. It exists only so the fast version has something to be checked against.

## `sliding_window_attention`: the version that really skips work
| Step | Code | Shape |
|---|---|---|
| pad T to a multiple of 64 | `F.pad(t, (0, 0, 0, pad))` | `(B,nh,T',hd)` |
| cut into blocks | `t.reshape(B*nh, nb, block, hd)` | `(B*nh, nb, 64, hd)` |
| add 1 empty block in front | `F.pad(kb, (0,0,0,0, window-1, 0))` | `(B*nh, nb+1, 64, hd)` |
| keys for block b = blocks b-1, b side by side | `cat([kf[:, i:i+nb] for i in range(window)], dim=2)` | `(B*nh, nb, 128, hd)` |
| small mask per window | `(kpos >= 0) & (kpos <= qpos)` | `(nb, 64, 128)` |
| attention inside each block | `F.scaled_dot_product_attention(qb, kw, vw, attn_mask=mask)` | `(B*nh, nb, 64, hd)` |
| back + drop padding | `reshape(B, nh, nb*64, hd)[:, :, :T]` | `(B,nh,T,hd)` |

**Where the saving comes from:** the score tensor per block is `64 x 128`, so the whole layer computes `T x 128` scores instead of `T x T`. Blocks that are too far back are never multiplied at all. That's the difference from "compute full attention then mask".

**The mask inside the window:**
- `qpos`: the real position of every query, `(nb, 64, 1)`.
- `start`: the position of the first key in each window, `(b - 1) * 64`. Negative for block 0, which means the empty padding block.
- `kpos = start + 0..127`: the real position of every key in the window.
- `kpos >= 0` drops the empty block. `kpos <= qpos` keeps it causal inside the window.

**Global tokens (if `n_global > 0`):** the first G keys/values are copied in front of every block's window (`expand`, so no real copy until the cat). Their mask is `g <= qpos` (causal) and `g < start` (not already inside the window, otherwise a token would be counted twice in the softmax).

**Why SDPA inside the blocks:** inside one block it's the same `softmax(q k^T / sqrt(hd)) v` as always. Run A uses the fused SDPA kernel, so run B uses it too. Otherwise the speed comparison would measure "fused vs hand-written" instead of "dense vs sparse".

## `SlidingWindowAttention(CausalSelfAttention)`
It inherits everything (c_attn, c_proj, RoPE, head split) and overrides only `attend()`. So A and B have **identical parameters** (29,946,240) and differ in exactly one thing. `Block` picks the class from `config.attn_type`.

## Tests (`tests/test_model.py`)
- **Fast == reference**, outputs and gradients, for 5 cases: T=256 (no padding), T=100 and T=7 (padding), with global tokens, and with G bigger than one block. Max diff 3.6e-07 (out), 9.5e-07 (grad).
- **Full coverage == dense:** T=128 with 2 blocks of 64, so the window covers everything. It must equal normal causal SDPA, and it does (3.6e-07).

---

## `benchmark.py`
Times forward + backward of **one attention layer** (fp16 on GPU), same weights, B=4, at T = 256 / 1024 / 2048. Three rows per length:
- `dense reference`: T×T matrix in memory, the naive way
- `dense SDPA`: run A
- `sliding`: run B

`avg keys per query` is counted from `window_mask`: dense = (T+1)/2, sliding is about 80 at T=256 and about 94 at 2048.
Peak memory is only measured on CUDA. Run it on Kaggle: `!python benchmark.py`.

---

# Mixture of Experts (Step 10a)

## `MoE(cfg)`
- `router = Linear(384, 4, bias=False)`: one score per expert for each token. 1,536 params.
- `experts`: 4 normal `MLP`s (the same class as the dense model), hidden = `expert_hidden_mult * 384`.
- Total for one layer with full-width experts: 1,536 + 4 x 1,181,568 = **4,727,808**.

## `forward(x)`, step by step
| Code | What it does | Shape |
|---|---|---|
| `x.view(-1, C)` | flatten batch and time: routing is per token, position doesn't matter | `(N, 384)`, N = B*T |
| `softmax(self.router(x))` | probability of each expert for each token | `(N, 4)` |
| `probs.topk(k)` | the k best experts per token and their probs | `(N, k)` twice |
| `top_p / top_p.sum()` (k > 1 only) | rescale the k probs to sum to 1 | `(N, k)` |
| `(top_i == e).nonzero(as_tuple=True)` | which tokens (and in which of their k slots) picked expert e | two `(n_e,)` |
| `expert(x[tok]) * top_p[tok, slot, None]` | run expert e **only on its tokens**, scale by their gate weight | `(n_e, 384)` |
| `out.index_add_(0, tok, y)` | add each result back into that token's row | `(N, 384)` |
| `self.probs, self.top_i = ...` | saved for the load-balancing loss and usage logging (10b) | |

Example with 8 random tokens and k=2:
```
token 0: probs [0.17, 0.34, 0.13, 0.36] -> experts [3, 1], weights [0.52, 0.48]
token 6: probs [0.21, 0.09, 0.52, 0.19] -> experts [2, 0], weights [0.71, 0.29]
tokens per expert: [4, 4, 2, 6]   (8 tokens x 2 = 16 slots)
```
Already uneven at random init. That's why 10b adds a load-balancing loss.

## Why top-1 keeps the raw probability
If you renormalize a single weight, it is always exactly 1.0. Then the main loss can't tell the router anything, because changing the router doesn't change the output. Demo: router gradient 2.372 with the raw prob, **0.000** renormalized. So top-1 uses the raw prob (like Switch Transformer), and top-2 renormalizes (like Mixtral / GShard).
The choice of *which* expert (`topk`) has no gradient at all. The router learns only through the gate weights.

## Why a loop over experts
4 experts means 4 loop iterations, each doing one big matmul on a gathered batch of tokens. A loop over *tokens* would be thousands of tiny matmuls. Big systems use a capacity factor and fixed-size buffers instead. We don't need that on one GPU.

## Tests
- **Matches the slow per-token loop** for k=1 and k=2: for every token, sum over its top-k of `weight x expert(token)`.
- **Router gets gradient** for k=1 and k=2, and the param count matches the formula.

---

# MoE wired into the model (Step 10b)

## Load-balancing loss (end of `MoE.forward`)
| Code | What it does | Shape |
|---|---|---|
| `torch.bincount(top_i.flatten(), minlength=E)` | count how many token slots each expert got | `(4,)` |
| `/ top_i.numel()` | turn counts into shares, `frac` sums to 1. No gradient (it's counting) | `(4,)` |
| `probs.mean(0)` | average router probability per expert. This part **has** a gradient | `(4,)` |
| `E * (frac * probs.mean(0)).sum()` | Switch loss: 1.0 when balanced, bigger when unbalanced | scalar |
| `self.load = frac` | kept for the `expert load:` log line | `(4,)` |

Why it works: the gradient goes through `probs.mean(0)`, weighted by `frac`. An expert with a big share of tokens gets a big push to lower its probability, so tokens spread out again.
Measured: **1.003** at random init, **1.985** when the router is forced to send everything to experts 0 and 1.

## `Block(config, layer)`
`use_moe = config.use_moe and layer % moe_every == moe_every - 1`. With 6 layers and `moe_every = 2`, that's blocks **1, 3, 5** (MLP, MoE, MLP, MoE, MLP, MoE). `GPT` passes the index: `Block(config, i)`. Everything else in the block is unchanged, because `MoE` takes `(B, T, C)` and returns `(B, T, C)` just like `MLP`.

## `GPT.forward` with MoE
```python
if self.config.use_moe and self.training:
    aux = sum(b.mlp.aux_loss for b in self.transformer.h if isinstance(b.mlp, MoE))
    loss = loss + self.config.aux_loss_coef * aux
```
- Sum over the 3 MoE layers, times 0.01. At balance that's about 0.03 on top of the CE.
- `self.training` is False during eval (`model.eval()`), so the **val loss is plain cross-entropy** and can be compared directly with runs A and B.
- 0.01 is the Switch Transformer value: big enough to stop collapse, small enough not to fight the main loss.

## Tests
- Runs C and C_k1: block types are `[MLP, MoE] * 3`, the param count matches `estimate_params`, and train loss minus eval loss = `0.01 * aux` exactly.
- Aux loss is about 1 at init and about 2 when 2 of 4 experts take everything.
- `toy_moe`, 100 steps on CPU: val 10.84 -> 8.33. Expert load stays spread out (e.g. `0.25 0.31 0.17 0.27`).
