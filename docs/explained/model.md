# `model.py` explained

Shape letters: **B** batch, **T** sequence length, **C** = n_embd = 384, **nh** = n_head = 6, **hd** = head_dim = 64.

---

## Part 1 — RoPE (Step 4a)

### The idea in 3 sentences (presentation version)
1. Split each 64-number query/key vector into 32 little 2D arrows, and rotate arrow *i* of a token at position *p* by angle *p × speed_i*.
2. Attention compares a query and a key with a dot product, which depends only on the **angle between** them. Rotating both by their positions leaves a difference of *(p_q − p_k) × speed*, so the score sees **distance**, not absolute position.
3. Different arrows spin at different speeds (1 rad/token down to 0.000133 rad/token), like the second/minute/hour hands of a clock, so both short and long distances are encoded.

### `rope_cache(head_dim, max_len, base=10000)`
```python
pair  = arange(0, 64, 2)            # 0, 2, ..., 62          (32,)
speed = base ** (-pair / head_dim)  # 1.0, 0.75, ..., 0.000133  (32,)
pos   = arange(max_len)             # 0 .. T-1                (T,)
angle = outer(pos, speed)           # angle[p, i] = p * speed_i   (T, 32)
return angle.cos(), angle.sin()     # two (T, 32) tables
```
Computed once in float32 and reused for every layer and every batch. No learned parameters.

### `apply_rope(x, cos, sin)`: x is `(B, nh, T, 64)`
```python
x1, x2 = x[..., 0::2], x[..., 1::2]   # even / odd numbers = each arrow's (x, y)   (B,nh,T,32)
r1 = x1*cos - x2*sin                  # 2D rotation matrix [[cos,-sin],[sin,cos]]
r2 = x1*sin + x2*cos
stack((r1, r2), -1).flatten(-2)       # (B,nh,T,32,2) -> (B,nh,T,64), interleaved back
```
`cos[:T]` has shape `(T, 32)` and broadcasts over B and nh. It's cast to `x.dtype` (fp16 on GPU) only *after* being computed in fp32.

### Verified behaviour (demo output)
| Test | Result |
|---|---|
| Vector length before/after rotation | 7.697 → 7.697 (rotation never stretches) |
| Position 0 | unchanged (angle 0) |
| q·k at (5,3), (105,103), (1005,1003) | 8.1960 for all three |
| q·k at (5,0), (105,100) | 11.7039 for both |

### Where RoPE is used
Inside attention (Step 4b), applied to **q and k only**, after splitting into heads. Never to v, and never to the token embedding.

---

## Part 2 — Causal self-attention (Step 4b)

### `causal_attention_reference(q, k, v)`: the math, by hand
| Line | What it does | Shape |
|---|---|---|
| `att = q @ k.transpose(-2, -1) / hd**0.5` | score of every query against every key, scaled so std ≈ 1 | `(B,nh,T,hd) @ (B,nh,hd,T) → (B,nh,T,T)` |
| `allowed = torch.tril(ones(T,T,bool))` | lower triangle: True where key ≤ query | `(T,T)` |
| `att.masked_fill(~allowed, -inf)` | the future gets −inf (→ weight exactly 0 after softmax) | `(B,nh,T,T)` |
| `F.softmax(att, dim=-1)` | normalize each query's row over the keys | `(B,nh,T,T)`, rows sum to 1 |
| `att @ v` | weighted average of value vectors | `(B,nh,T,T) @ (B,nh,T,hd) → (B,nh,T,hd)` |

Demo weights for T=4 (row = query):
```
[1.00, 0.00, 0.00, 0.00]
[0.49, 0.51, 0.00, 0.00]
[0.57, 0.29, 0.14, 0.00]
[0.17, 0.24, 0.39, 0.20]
```
Marked "REFERENCE": it builds the whole T×T matrix, so it's only used in tests.

### `CausalSelfAttention.__init__`
- `c_attn = Linear(384, 1152)`: q, k, v for all heads in one matmul. Params 384·1152 + 1152 = 443,520.
- `c_proj = Linear(384, 384)`: mixes the 6 heads' outputs. Params 147,840.

### `CausalSelfAttention.forward(x, cos, sin)`
```python
q, k, v = self.c_attn(x).split(C, dim=2)          # (B,T,1152) -> 3 × (B,T,384)
q = q.view(B,T,6,64).transpose(1,2)               # (B,T,384) -> (B,T,6,64) -> (B,6,T,64)
q, k = apply_rope(q,...), apply_rope(k,...)       # positions (q and k only)
y = self.attend(q, k, v)                          # (B,6,T,64)
y = y.transpose(1,2).contiguous().view(B,T,384)   # merge heads
return self.c_proj(y)                             # (B,T,384)
```
Heads are moved to dim 1 so they act like an extra batch dimension: all 6 are computed in parallel by the same matmul.

### `attend(q, k, v)` (added in Step 8)
Dense version: `F.scaled_dot_product_attention(q, k, v, is_causal=True)`, a fused kernel that doesn't store T×T. It's a separate method so `SlidingWindowAttention` (in `train_gpt2.py`) can override **only this one method**. The q/k/v projections, RoPE, head split and `c_proj` stay exactly the same, so run B differs from run A in the attention pattern and nothing else.

### Tests (`tests/test_model.py`)
- **Causality:** change token 10 → outputs 0–9 are identical, outputs 10+ change.
- **Reference == fused:** max difference 1.9e-07.

---

## Part 3 — MLP / feed-forward (Step 4c)

> The `MLP` class now lives in `train_gpt2.py` (written step by step there, same math). `model.py` keeps RoPE and attention.

### The idea in 2 sentences (presentation version)
Attention is when tokens **talk to each other**. The MLP is when each token **thinks alone** with the same small network: expand to 4× width, bend with GELU, shrink back.

### `MLP.__init__(cfg, hidden=None)`
- `hidden = hidden or 4 * 384 = 1536`. Passing `hidden` lets Step 10 reuse this class as an MoE expert.
- `c_fc = Linear(384, 1536)`: 384·1536 + 1536 = **591,360** params. "1536 feature detectors."
- `gelu = GELU(approximate="tanh")`: the exact variant GPT-2 used.
- `c_proj = Linear(1536, 384)`: 1536·384 + 384 = **590,208** params. Writes the findings back.
- Total **1,181,568**, which is 2/3 of the block's attention + MLP weights.

### `MLP.forward(x)`
```python
h = self.gelu(self.c_fc(x))           # (B,T,384) -> (B,T,1536)
return self.dropout(self.c_proj(h))   # (B,T,1536) -> (B,T,384)
```
`nn.Linear` multiplies only the last dimension, so each of the B×T token vectors goes through the network separately. There's no loop and no mixing.

### Why the GELU is essential
`c_proj(c_fc(x)) = W2(W1 x + b1) + b2 = (W2 W1) x + (W2 b1 + b2)`: that's just **one** 384→384 Linear. The 1536-wide middle would be wasted. GELU breaks the collapse.

| x | −3 | −1 | −0.5 | 0 | 0.5 | 1 | 3 |
|---|---|---|---|---|---|---|---|
| ReLU | 0 | 0 | 0 | 0 | 0.50 | 1.00 | 3.00 |
| GELU | −0.00 | −0.16 | −0.15 | 0 | 0.35 | 0.84 | 3.00 |

### Test
Changing token 10 changes **only** output position 10 (attention changed 10..15). Param count == `estimate_params` formula.

---

## Token embedding (lives in the `GPT` class, Step 4e)
`nn.Embedding(50257, 384)`: a `(50257, 384)` table, and `wte(ids)` just picks rows: `(B, T) → (B, T, 384)`. Demo: `" the cat and the dog"` → `[262, 3797, 290, 262, 3290]`. Both `' the'` tokens get **identical** vectors, which is why attention needs RoPE to know order.
