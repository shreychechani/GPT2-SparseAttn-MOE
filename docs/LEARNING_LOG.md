# Learning Log

One entry per step. Read this before presenting.

---

## Step 0 — Setup (venv, dependencies, git, .gitignore)

**What we built**
- `.venv/`: a Python virtual environment (local Python 3.14, stdlib `venv`).
- `requirements.txt`: 7 dependencies with minimum versions (`>=`).
- A git repo on branch `main`, plus a `.gitignore` that keeps out the venv, `.env`, `data/`, `*.bin`, checkpoints (`*.pt`) and editor junk.
- Checked: everything imports, `tiktoken` round-trips text (vocab 50257), and torch does a matmul. CUDA isn't available locally (Mac M4), but MPS is.

**Why we did it**
- A venv isolates this project's packages from the system Python, so versions don't clash with other projects and the setup can be rebuilt from `requirements.txt`.
- `.gitignore` stops three disasters: leaking the HF token (`.env`), pushing a GB-sized dataset to GitHub, and committing a venv that only works on one machine.
- What each dependency does: `torch` (tensors, autograd, layers, fp16), `numpy` (memmap token files), `tiktoken` (GPT-2 tokenizer), `datasets` (download the HF dataset), `huggingface_hub` (login for the gated dataset), `tqdm` (progress bars), `matplotlib` (plots).

**Alternatives and why not**
- *conda*: heavier, and it brings its own package ecosystem. We don't need its compiled non-Python libraries, so pip + venv is enough.
- *uv* (a fast pip replacement, already installed): a good choice, but it's one more tool to explain. Plain `venv` + `pip` is what everyone knows and what Kaggle uses.
- *Exact version pins (`torch==2.15.0`)*: they make a build reproducible, but on Kaggle they would make pip replace the preinstalled CUDA build of torch. Minimum versions (`>=`) work in both places.
- *Matching Kaggle's Python version exactly*: we use the local 3.14. Our code only uses plain, stable features, so a minor version difference is very unlikely to matter. Check `!python --version` on Kaggle in Step 7.

**Gotchas**
- The torch download is large and slow on a weak connection (pip printed "Connection interrupted… resuming"). That's normal.
- **Local = CPU/MPS, Kaggle = CUDA.** fp16 autocast + GradScaler is a CUDA thing. Locally we'll run the tiny toy config on CPU, so code must pick the device rather than hard-code `"cuda"`.
- In recent PyTorch, `torch.cuda.amp.GradScaler` is deprecated in favour of `torch.amp.GradScaler("cuda")`. Same thing, new name. We'll use the new one in Step 5.
- Always activate the venv (`source .venv/bin/activate`) or call `.venv/bin/python` directly. Otherwise you run the system Python, which doesn't have these packages.

**What comes next**
Step 1: concepts only, no code. What a language model does, tokens, next-token prediction, and loss.

**My check question and the correct answer**
- Q: Our `requirements.txt` lists `torch`. Kaggle already has torch installed, built for CUDA. What could go wrong if the Kaggle notebook ran `pip install -r requirements.txt`, and what should it do instead?
- A: (Skipped by me, answer given by Claude.) With `==` pins, or if Kaggle's torch were older than our minimum, pip would download a generic ~2 GB torch wheel and replace Kaggle's CUDA-matched build. That wastes minutes, can mismatch the GPU driver, and can break preinstalled packages that depend on torch. Upgrading `datasets` can also pull in new `pyarrow`/`huggingface_hub` versions that break other preinstalled packages. With our `>=` minimums, pip *probably* keeps Kaggle's torch, which is exactly why we chose `>=`. Safest option: on Kaggle, install only what's missing (`pip install -q tiktoken`, plus anything else that fails to import), then check `torch.cuda.is_available()` is `True`.

---

## Step 1 — Concepts: language model, tokens, next-token prediction, loss (no project code)

**What we built**
Nothing in the repo. We built a mental model and checked it with real numbers from tiktoken and `F.cross_entropy`.
- A **language model** maps "tokens so far" → a probability for every possible next token (50257 of them).
- **Generation** = predict → sample one token → append → repeat (autoregressive).
- **Training data trick:** from one chunk of T+1 tokens we make `x = tokens[0:T]` and `y = tokens[1:T+1]` (shifted by one), which gives T predictions at once. The model may only look at positions ≤ t when predicting position t (causal).
- The model outputs **logits** (raw scores). **Softmax** turns them into probabilities. **Cross-entropy loss** = −ln(probability given to the correct token), averaged over all positions.
- **Perplexity** = e^loss = "how many tokens the model is effectively choosing between".

**Real numbers we saw**
- `"The cat sat on the mat."` → `[464, 3797, 3332, 319, 262, 2603, 13]` = `'The',' cat',' sat',' on',' the',' mat','.'`. The leading space is part of the token.
- `"Shrey trains a GPT"` → `'Sh','rey',' trains',' a',' G','PT'`: a rare word gets split into pieces. EOT (end-of-text) id = 50256.
- Toy logits `[2.0, 1.0, 0.1, -1.0]` → softmax `[0.638, 0.235, 0.095, 0.032]` → loss 0.449 if the correct answer is word 0, and 3.449 if it is word 3.
- −ln(p): p=1 → 0, p=0.5 → 0.693, p=0.1 → 2.303, p=0.01 → 4.605.

**Why we did it**
Every later piece (embeddings, attention, MoE, the training loop) exists to make that one probability for the correct next token higher. If you understand the loss, you understand what "better" means in every run comparison.

**Alternatives and why not**
- *Masked LM (BERT-style: fill in blanks using both sides).* Good for understanding text, but it can't naturally generate left-to-right. We want generation plus a clean, comparable loss.
- *Word-level tokens.* The vocabulary explodes (every name, typo and number), and unseen words become "unknown".
- *Character-level tokens.* Tiny vocabulary, but sequences get ~4× longer, so a 256-token context would cover only about a sentence or two, and attention cost grows with length.
- *BPE subwords (what we use).* A fixed 50257 vocab, no unknown words (worst case it falls back to bytes), and about 4 characters per token for English.

**Gotchas**
- Tokens ≠ words. `' cat'` (with the space) and `'cat'` are different ids.
- Loss uses the natural log (ln), so perplexity = e^loss, not 10^loss or 2^loss.
- A low *training* loss alone proves nothing (the model could memorize). We judge runs on *validation* loss: text the model never trained on.

**What comes next**
Step 2: `prepare_data.py`. We download tiny-webtext, turn all the text into token ids with EOT between documents, and save them as `uint16` memmap files.

**My check question and the correct answer**
- Q: Right after initialization, the model's predictions are roughly uniform over the vocabulary. What loss should you expect at step 0, and why is that number useful?
- A: (Skipped by me, answer given by Claude.) Uniform means p(correct) = 1/50257, so loss = −ln(1/50257) = ln(50257) ≈ **10.82** (perplexity 50257, i.e. pure guessing). It's useful as a sanity check: at step 0 the loss should be about 10.8. If it's much higher (say 20+), the initial logits are too large and the model is confidently wrong at random, which points to a bad weight initialization.

---

## Step 2 — `prepare_data.py` (download → tokenize → uint16 .bin files)

**What we built**
A script that streams `nampdn-ai/tiny-webtext` (train split only). Each row has two texts: `human` (a real web excerpt from Falcon-RefinedWeb) and `bot` (a Falcon-7B-Instruct commentary on it). **Decision: we train on `human` only, all rows (~331M tokens).** `--columns human,bot` still exists, but every run uses the default. It holds out 0.5% of *rows* at random (seeded) for validation, tokenizes with tiktoken GPT-2 BPE adding an EOT after every document, and appends the ids as raw `uint16` bytes to `data/train.bin` / `data/val.bin`. It runs to the end of the data (or stops early at `--target_tokens` for quick tests), then saves `data/meta.json` (counts, seed, vocab) and reopens `train.bin` as a memmap to decode the first 40 tokens as a check.

**Why we did it**
- **Tokenize once, ahead of time:** training never waits on CPU tokenization, and runs A/B/C/D read *exactly the same bytes*. That's the fair-comparison rule built into the data itself.
- **uint16:** ids go up to 50256 < 65535, so 2 bytes/token. 331M tokens ≈ 0.66 GB instead of 2.6 GB as int64.
- **memmap:** the file stays on disk. The OS loads only the pages a batch touches, so startup is instant and RAM use is tiny however big the file is.
- **Packing with EOT (no padding):** documents are glued end to end with an EOT separator, so every position in a training chunk is a real token. Padding would waste compute on fake tokens.
- **Split by row (= human+bot pair), not by single document:** the `bot` text paraphrases its `human` text. If one went to train and the other to val, val would partly test memorization (leakage). Whole rows go to one side.
- **Streaming:** reads shards on the fly and stops at the target, with no full download or Arrow conversion of the whole 1.24 GB first.

**The data decision: human only (locked for all runs)**
- Considered: `human` only (~331M tokens, real text) vs `human`+`bot` (~659M, half AI-written).
- Chose `human` only because: (1) "20 tokens/param" misleads for tiny models, since ~19.3M of ~30M params are the embedding table; against the ~10.6M non-embedding params, 331M tokens ≈ 31 tokens/param, which is plenty. (2) Val loss then measures "predict real web text", not "imitate Falcon-7B's style", which is easier to defend. (3) Shorter runs leave GPU quota for extra runs (e.g. MoE top-1 vs top-2).
- Cost: MoE gains may be a bit smaller with less data. If Run A's loss is still clearly falling at the end, a second pass over the data is fine (Muennighoff et al. 2023: up to ~4 epochs of repeated data is almost as good as fresh data).
- Rule: never change this between runs. The data must be identical for A/B/C/D.

**Alternatives and why not**
- *Tokenize on the fly in the training loop.* The CPU becomes the bottleneck, the same work is repeated every run, and it's harder to guarantee identical data across runs.
- *nanoGPT-style `load_dataset` + `.map(num_proc=…)` + `train_test_split`.* Fine, but it downloads and converts the entire dataset into an Arrow cache even though we may stop early. Uses more disk and time on Kaggle.
- *Use the dataset's own `val` split.* **No.** Its only file has the same LFS hash as train shard `train-00396`: it's a byte-identical copy, so it would leak training data into validation and make val loss look too good.
- *Train our own tokenizer.* More work and a non-standard vocab, which makes results harder to compare with GPT-2 literature. tiktoken GPT-2 is standard and fast.
- *Pre-allocate the memmap at full size.* Needs the final token count in advance, which streaming doesn't give. Appending raw bytes produces the identical file format.

**Gotchas**
- `encode_ordinary` (not `encode`): a literal `"<|endoftext|>"` string inside web text is tokenized as normal text pieces (`'<','|','end',…`), never as id 50256. Only *our* EOTs are real document boundaries. Tested: 2 EOTs, not 3.
- The `assert arr.max() < 2**16` guards the uint16 cast. NumPy would silently wrap a too-large id around instead of erroring.
- **My first guess at the column name was wrong** (I guessed `text`/`content`, but the real columns are `human`, `bot`, `human_repeat_ratio`, `bot_repeat_ratio`, `part_of_speech`). Lesson: look at real rows before writing parsing code. Now the script takes `--columns` and fails loudly if a column is missing.
- **Token budget (measured):** 2,276,083 rows, about 145 tokens (human) + 143 (bot) per row. Human-only ≈ 331M tokens, both ≈ 659M. The original "600M tokens" plan was based on a guess before we'd seen the data.
- The `bot` column is LLM-generated (synthetic): fluent but more repetitive (repeat ratio ≈ 0.63 vs ≈ 0.25–0.42 for human), and sometimes off-topic from its human text. One reason we left it out.
- **Documents are short (~145 tokens, shorter than our 256 context).** Each 256-token training chunk usually spans 2 or more unrelated documents. Important for Step 8: this data barely contains long-range dependencies, so a long-context *quality* test (1024–2048) needs long documents from a separate eval set. Speed/memory benchmarks are unaffected.
- The real 2M-token test (human only) took ~10 s: 2,024,652 train tokens from 14,336 rows. Small samples give a val share that wobbles around 0.5% (checked against the seeded RNG). It averages out over 2.28M rows.
- Log in with `hf auth login` in a normal terminal, never by pasting the token into a chat or code. Use a **Read** token (least privilege), and verify with `hf auth whoami`.
- On Kaggle, tokenizing every session is wasteful. Better to run it once and save the output as a Kaggle Dataset (Step 7).

**What comes next**
Step 3: `config.py`. Dataclass configs for runs A–D plus a CPU toy config, and we count the ~30M parameters by hand.

**My check question and the correct answer**
- Q: We store tokens as `uint16`. Suppose someone later switches to a tokenizer with a 100,000-token vocabulary but keeps `dtype=np.uint16`, and the assert has been deleted. What exactly happens to token id 70,000, and why would training not crash?
- A: (Skipped by me, answer given by Claude.) 70,000 doesn't fit in uint16 (max 65,535), so NumPy silently wraps it to 70,000 − 65,536 = **4,464**. Training wouldn't crash, because 4,464 is a valid token id that the embedding can look up. The model would just quietly learn from the wrong token. That's why the `assert` exists: a loud crash beats silently corrupted data.

---

## Step 3 — `config.py` (all run settings + parameter count by hand)

**What we built**
- `ModelConfig` (architecture) and `TrainConfig` (optimization/system) as **frozen dataclasses**.
- `RUNS`: A, B, C, C_k1, D, toy. Every run is `replace(A, <one change>)`, so the one-change-per-run rule is visible in code.
- `estimate_params()`: the hand-derived formula, which returns total and active parameters. Step 4 will check it against the real model.

**The hand count for run A (d = 384, vocab V = 50257, context T = 256, 6 layers, biases on)**
| Piece | Formula | Count |
|---|---|---|
| Token embedding | V·d | 19,298,688 |
| Position embedding | T·d | 98,304 |
| Per block: 2 LayerNorms | 2·(2d) | 1,536 |
| Per block: attention qkv | d·3d + 3d | 443,520 |
| Per block: attention output proj | d·d + d | 147,840 |
| Per block: MLP up (d→4d) | d·4d + 4d | 591,360 |
| Per block: MLP down (4d→d) | 4d·d + d | 590,208 |
| **Per block total** | 12d² + 13d | **1,774,464** |
| × 6 blocks | | 10,646,784 |
| Final LayerNorm | 2d | 768 |
| LM head | 0 (tied with token embedding) | 0 |
| **Total** | | **30,044,544** |
- **Update in Step 4a:** we switched to RoPE, so the position-embedding row (98,304) is gone. **Run A = 29,946,240**, C = 40,584,960 total / 33,495,552 active. `python config.py` prints the current numbers.
- 64% of the model (19.3M) is the token-embedding table. Only ~10.6M params do the "thinking".
- Run C: 3 of 6 MLPs become 4 experts plus a router (d·4 = 1,536). Total is 40.7M, but only 33.6M are *active* per token with top-2, and 30.05M with top-1.

**Why we did it**
- One source of truth: `train.py --run B` looks up `RUNS["B"]`, so no hyperparameter can silently differ between runs.
- `frozen=True` makes the config read-only, so a typo like `cfg.n_layer = 12` mid-run fails loudly.
- Computing params by hand first means Step 4 has a known correct answer to test against.

**Alternatives and why not**
- *argparse flags for everything:* dozens of flags, and runs get defined by command lines that are easy to mistype and hard to compare. We keep only `--run NAME`.
- *YAML/JSON files:* needs a parser, has no types and no autocomplete, and lives in separate files. A dataclass is plain Python, typed and diff-able.
- *Plain dicts:* a typo like `cfg["n_layers"]` just creates a new key silently. A dataclass raises an error.
- *Padding vocab 50257 → 50304 (a multiple of 64), as nanoGPT does:* GPU matrix multiplies run faster on round sizes. A real speed win, but it adds a detail to explain. It can be added later for all runs without breaking fairness.

**Gotchas / honest notes**
- **Run C top-2 is not compute-matched with A.** Each token runs 2 full-size experts in 3 blocks, so about 33.6M active params vs 30.0M. A lower loss for C could partly come from more compute per token. Top-1 (`C_k1`) *is* compute-matched. Fix options for Step 10: half-width experts for top-2 (`expert_hidden_mult=2`), or report both honestly.
- **Sparse attention at context 256 will not improve loss.** With `attn_block=64, window_blocks=2`, each token sees 64–128 previous tokens instead of up to 256. Expect equal or slightly *worse* loss and a small speedup. Its real benefit shows at 1024–2048 context (Step 8).
- Sliding attention has the same parameters as dense. Sparsity changes *which* tokens interact, not the weights.
- The toy config keeps vocab 50257, because the vocab must match the tokenizer. So the toy model is 3.3M params, 97% of them embedding.
- `lr=1e-3` and the batch size are reasonable starting guesses, not tuned values. If Run A shows problems, we fix them *once*, before B/C/D, and never per run.
- `dropout=0.0`: we see each token about once, so memorization isn't the main risk, and dropout would only slow learning.

**What comes next**
Step 4a: `model.py` begins with token and position embeddings.

**My check question and the correct answer**
- Q: Later we'll raise the context from 256 to 512. How many parameters does run A gain, and why so few?
- A: (Skipped by me, answer given by Claude.) Only the position-embedding table depends on T: 256 × 384 = **98,304** more params (+0.3%). Attention and MLP weights don't depend on sequence length. Longer context costs compute and memory (attention is O(T²)), not parameters. (If we switch to RoPE, there is no position table at all, so it's 0.)

---

## Step 4a — Inputs: token embedding + RoPE (start of `model.py`)

**Decision made first (locked): RoPE instead of GPT-2's learned position table.**
Attention is order-blind (it treats tokens like a bag), so the model needs position information. A learned table (original GPT-2) has one row per position. A model trained at 256 then has *no row* for position 300, so it can't run longer than its training length. That would make the "B is better at long context" claim untestable without 2–4× more expensive training at 1024+. RoPE has no table and depends only on the *distance* between tokens. A sliding-window model trained at 256 can then run at 2048, and every distance it sees was already seen in training. It's also what LLaMA and DeepSeek (whose DSA we build in run D) use.

**What we built**
- `rope_cache(head_dim, max_len, base)`: cos and sin of angle = position × speed, for every position and pair, shape `(T, hd/2)`. Speeds go from 1 rad/token (pair 0) down to ~0.000133 (pair 31).
- `apply_rope(x, cos, sin)`: treats each head vector `(hd=64)` as 32 2D arrows and rotates arrow i by its angle with the 2D rotation matrix. `(B, nh, T, hd) → (B, nh, T, hd)`.
- Token embedding: just `nn.Embedding(50257, 384)`, a lookup table. It lives in the `GPT` class (Step 4e), together with weight tying.

**What the demo showed (real numbers)**
- `" the cat and the dog"` → ids `[262, 3797, 290, 262, 3290]` → `(1, 5) → (1, 5, 384)`. Row lookup confirmed: `wte(ids)[0,1] == wte.weight[3797]`.
- `' the'` at position 0 and at position 3 gets **identical** vectors. Embeddings alone carry no position info.
- Rotation keeps each vector's length exactly (7.697 → 7.697). Position 0 is unchanged (angle 0).
- **Score depends only on distance:** q·k = 8.1960 for positions (5,3), (105,103) and (1005,1003). It's 11.7039 for both (5,0) and (105,100).

**Why we did it**
Every later component sees tokens as `(B, T, C)` vectors. Embedding provides *what* each token is. RoPE, applied to queries and keys inside attention (Step 4b), provides *where it is relative to the others*.

**Alternatives and why not**
- *Learned absolute positions (GPT-2):* simplest (1 line), but can't run past its training length. Rejected for the long-context reason above.
- *Sinusoidal (original Transformer, 2017):* fixed sin/cos vectors *added* to the embeddings. Can go longer in principle, but works poorly in practice beyond training length, because the absolute position leaks into everything.
- *ALiBi:* adds a penalty proportional to distance to the attention scores. Also simple and relative, but less common today, and DSA/DeepSeek are built around RoPE.
- *One-hot × matrix instead of `nn.Embedding`:* mathematically the same, but it multiplies by 50,256 zeros per token. A lookup just copies one row.

**Gotchas**
- RoPE is applied to **queries and keys only**, never to values. Position should affect *who attends to whom*, not *what information gets copied*.
- `head_dim` must be even (pairs). 384 / 6 = 64 ✓.
- We pair neighbouring numbers `(0,1), (2,3), …`. Many libraries pair `i` with `i + hd/2` instead. That's just a fixed reordering, mathematically equivalent, but you can't mix the two styles in one model.
- Cos/sin are computed in float32, then cast to the input's dtype (fp16 on Kaggle). At position 2000, angles reach 2000 radians, and computing them directly in fp16 would lose precision.

**What comes next**
Step 4b: causal self-attention. Queries, keys and values; scores; causal mask; softmax; weighted sum of values. RoPE gets plugged into q and k there. This is a core part, so you'll try writing the key lines first.

**My check question and the correct answer**
- Q: In the demo, (5,3) and (105,103) gave the same score. Would the score for (3,5), i.e. the query *before* the key, distance −2, be the same as for (5,3)? Why or why not? (And in a causal model, does that case ever happen?)
- A: (Skipped by me, answer given by Claude.) **Not the same in general.** RoPE encodes *signed* distance: the score is q·R(angle of k − angle of q)·k, so (5,3) uses a rotation of −2 steps and (3,5) one of +2 steps. Measured with random q, k: (5,3) = −10.14, (3,5) = −10.28. RoPE knows "2 *before*" from "2 *after*". In a causal model the case never happens anyway: a query never attends to a key in its future (the causal mask removes it).

---

## Step 4b — Causal self-attention (`CausalSelfAttention` + `causal_attention_reference`)

**What we built**
- `causal_attention_reference(q, k, v)`: attention written by hand in 4 lines (scores → mask → softmax → weighted sum of v). A **reference** used for testing, not training.
- `CausalSelfAttention`: one Linear makes q, k, v (C→3C); split into 6 heads `(B,T,C) → (B,nh,T,hd)`; RoPE on q and k; attention through PyTorch's fused `F.scaled_dot_product_attention(is_causal=True)`; merge heads `(B,nh,T,hd) → (B,T,C)`; output Linear `c_proj`.
- `tests/test_model.py`: RoPE distance test, a causality test (changing token 10 must not change outputs 0–9), and reference == fused (max diff 1.9e-07). (I wrote the core lines at my request after the hint stage.)

**The 4 core lines**
```python
att = q @ k.transpose(-2, -1) / hd**0.5                 # (B,nh,T,T) scores
att = att.masked_fill(~allowed, float("-inf"))           # hide the future
att = F.softmax(att, dim=-1)                             # each query row sums to 1
return att @ v                                           # (B,nh,T,hd) weighted mix of values
```
Tiny demo (T=4): weights row 0 = [1, 0, 0, 0], row 1 = [0.49, 0.51, 0, 0], row 3 = [0.17, 0.24, 0.39, 0.20]. Lower-triangular, and rows sum to 1.

**Why we did it**
Attention is the only place where tokens exchange information. Everything else (MLP, LayerNorm) works on each token separately. The causal mask is what makes next-token prediction honest.

**Alternatives and why not**
- *1 head × 384:* one relationship type per layer. 6 × 64 has the same parameters and more flexibility.
- *3 separate Linears for q, k, v:* same parameters, slower (3 small matmuls vs 1 big one).
- *Train with the hand-written version:* it stores the full T×T matrix per head (≈6 GB fp32 per layer at T=2048, batch 64). The fused kernel never stores it. Hand version = understanding + test oracle.
- *Mask with 0, or mask after softmax:* wrong. e^0 = 1, so a 0 score still gets weight (demo: token 0 put 65% of its attention on the future). Zeroing after softmax breaks "rows sum to 1". Use −inf *before* softmax.

**Gotchas**
- The `/ √hd` scale: q·k with hd=64 has std ≈ 8. Softmax([8,4,0,−4]) = [0.98, 0.02, 0, 0] (almost one-hot → vanishing gradients). After /8: [0.46, 0.28, 0.17, 0.10].
- `softmax(dim=-1)`: the last dim is the **keys**. Wrong dim = normalizing over queries, which is silently wrong.
- `.contiguous()` before `.view()` when merging heads: `transpose` only changes the strides, and `view` needs a contiguous memory layout.
- Row 0 of the mask always attends 100% to itself. That's fine: it's the only token it is allowed to see.
- Fair-speed note for Step 8: sparse attention must also use the fused kernel internally, or the A-vs-B speed comparison is unfair.

**What comes next**
Step 4c: the MLP (feed-forward) with GELU. The per-token "thinking" part.

**My check question and the correct answer**
- Q: The hand-written version stores `att` with shape (B, nh, T, T). With B=64, nh=6, T=256, how many numbers is that, per layer? And at T=2048? What does this tell you about why sparse attention matters?
- A: *(Skipped by me, answer given by Claude.)* 64 × 6 × 256 × 256 ≈ **25.2M numbers** per layer (~100 MB in fp32). At T=2048: 64 × 6 × 2048² ≈ **1.61B numbers** (~6.4 GB). That's 8× the context but **64×** the memory, because the score matrix is T × T (quadratic). Sparse attention makes each query see only a fixed window, so the cost grows linearly with T.

---

## Step 4c — MLP / feed-forward (`MLP` in `model.py`)

**What we built**
- `MLP(cfg, hidden=None)`: `c_fc` Linear 384→1536, GELU (tanh approximation, as in GPT-2), `c_proj` Linear 1536→384, dropout. Shapes `(B,T,384) → (B,T,1536) → (B,T,384)`.
- `hidden` can be passed in, so Step 10 can reuse this exact class as one MoE expert.
- Test: changing token 10 changes **only** output 10 (attention changed 10..15), and the param count is 1,181,568 = `mlp_dense` from Step 3.

**Why we did it**
Attention moves information *between* tokens. The MLP *processes* it inside each token (it holds a lot of the model's stored knowledge). It is **67%** of a block's attention + MLP weights (1,181,568 vs 591,360), so it is the part MoE will scale up.

**Alternatives and why not**
- *ReLU:* hard corner at 0. A neuron that's always negative gets zero gradient forever ("dead neuron"). GELU is smooth: −1 → −0.16, 0.5 → 0.35, 3 → 3.
- *SwiGLU (LLaMA/DeepSeek):* slightly better, but needs 3 matrices instead of 2 and changes the parameter count. Not worth leaving the GPT-2 baseline for.
- *2× or 8× hidden width:* 4× is the GPT standard, so it needs no justification.
- *No nonlinearity:* two Linears in a row collapse into one Linear (see check question).

**Gotchas**
- `nn.Linear` only acts on the **last** dim. That alone is what makes the MLP per-token. No loop over T is needed.
- `nn.GELU()` defaults to the *exact* (erf) GELU. GPT-2 used `approximate="tanh"`. The difference is tiny, but we match GPT-2.
- The MLP never sees position or other tokens. Everything it knows about context came in through attention first.

**Later change:** the `MLP` moved to my own model file (first called `shrey_gpt2.py`, now `train_gpt2.py`) (same layers, outputs identical, max diff 0.0). `model.py` now holds only RoPE and attention.

**What comes next**
Step 4d: the transformer block. LayerNorm → attention → add back (residual), then LayerNorm → MLP → add back.

**My check question and the correct answer**
- Q: If we deleted the GELU, so `out = c_proj(c_fc(x))`, what would those two Linear layers be equivalent to, and why is that a problem?
- A: *(Skipped by me, answer given by Claude.)* `W2(W1 x + b1) + b2 = (W2 W1) x + (W2 b1 + b2)`: that's a single 384→384 Linear layer. The 1536-wide middle adds nothing, and stacking layers stays linear, so the model loses most of its power. GELU stops this collapse.

---

## Step 5a — `train.py` part 1: batches from `train.bin`

> **Replaced** by the Karpathy-style rewrite (see "Step 5 rewrite" below). Kept here for the reasoning.

**What we built**
- `load_tokens(data_dir, split)`: opens `train.bin` / `val.bin` as a uint16 memmap.
- `chunk_order(data, block_size, seed)`: cuts the data into non-overlapping 256-token chunks and shuffles them **once** with a private `torch.Generator` (seed 1337). Returns the start position of each chunk.
- `get_batch(data, starts, block_size, device)`: builds `x = data[i : i+T]` and `y = data[i+1 : i+T+1]` for each start, so both are `(B, T)` int64. Uses pinned memory on CUDA.
- Demo: local 2,024,652 tokens → 7,908 chunks. `x[0][:8] = [24610, 44158, 290, ...]`, `y[0][:8] = [44158, 290, ...]`: ' Registration' → ' Deposit', ' Registration Deposit' → ' and'. Full data: ~1.29M chunks → ~5,050 steps per epoch (64 × 4 sequences per step).

**Why we did it**
The model learns from `(x, y)` pairs where y is x shifted by one. Every one of the T positions is a separate next-token example, and the causal mask keeps each position from seeing its own answer.

**Alternatives and why not**
- *Random windows each batch (nanoGPT):* in one epoch about 37% of tokens are never seen and others are repeated. It also uses the global RNG, which model init uses too, so runs with different parameter counts (MoE) would get **different batches**. That breaks the "same data" rule.
- *Load the whole file into RAM:* works on Kaggle (660 MB), but a memmap reads only what's needed and was already chosen in Step 2.

**Gotchas**
- `.astype(np.int64)`: `nn.Embedding` and `cross_entropy` need int64 (long) indices. uint16 is only for storage on disk.
- `(len(data) - 1) // block_size`: the `-1` makes sure the last chunk's `y` still has its final target token.
- Chunks cross document boundaries (an EOT in the middle). That's fine. It's packing, and the model learns that EOT means "new document".
- Resuming is simple: batch k is always the same chunks, so we only need to save the step number.

**What comes next**
Step 5b: the optimizer (AdamW, weight decay only on 2D weights) and the LR schedule (warmup + cosine decay).

**My check question and the correct answer**
- Q: If we made a mistake and set `y = x` (no shift), what would the loss go down to, and why would the trained model be useless?
- A: *(Skipped by me, answer given by Claude.)* About **0**. Position t can attend to itself, so the model just learns to copy the current token. When generating, it would predict the same token again and again (`the the the ...`). It never learns to predict anything new.

---

## Step 5b — `train.py` part 2: AdamW + LR schedule

> Same ideas, now written the Karpathy way: `configure_optimizers` lives in the `GPT` class, and `get_lr(it)` is in `train.py`.

**What we built**
- `configure_optimizer(model, tcfg, device)`: AdamW with two param groups. **Decay** (wd 0.1): 25 tensors with dim ≥ 2 (Linear weights + embedding), 29,915,520 params. **No decay**: 50 tensors (biases + LayerNorm), 30,720 params. `fused=True` on CUDA.
- `get_lr(it, tcfg, max_iters)`: linear warmup 0 → 1e-3 over 200 steps, then cosine down to 1e-4.
- Demo LRs (5,050 steps): 0 → 5e-6, 199 → 1e-3, 1000 → 9.4e-4, 2625 → 5.5e-4, 4000 → 2e-4, 5049 → 1e-4.

**Why we did it**
The optimizer turns gradients into weight updates. The schedule controls how big the updates are over time: careful at the start, big in the middle, tiny at the end so the model settles.

**Alternatives and why not**
- *SGD:* transformer layers need very different step sizes, and Adam gives each parameter its own.
- *Adam + L2:* the penalty gets divided by Adam's adaptive scale, so big-gradient weights barely decay. AdamW decouples it.
- *beta2 = 0.999 (default):* reacts too slowly to gradient spikes. 0.95 is the GPT-3/LLaMA choice.
- *No warmup:* random weights + empty Adam statistics + full LR = early loss explosions.
- *Constant LR:* keeps bouncing around the minimum, so the final loss is higher.
- *WSD schedule:* nice for extending runs, but cosine is the standard GPT recipe.

**Gotchas**
- Weight tying: `model.parameters()` returns the shared `wte`/`lm_head` tensor only once (total = 29,946,240), so it isn't updated twice.
- Don't decay LayerNorm scales: they should stay around 1, and decay would pull them toward 0.
- `get_lr` uses `it + 1` in warmup so step 0 doesn't get LR 0 (a wasted step).
- We set the LR by hand each step (`for g in opt.param_groups: g["lr"] = lr`) instead of using a PyTorch scheduler. After a resume, the LR then comes straight from the step number.

**What comes next**
Step 5c: the training loop itself. Forward with fp16 autocast, `loss / grad_accum`, GradScaler backward, gradient clipping, optimizer step.

**My check question and the correct answer**
- Q: Our LayerNorm's scale (`ln.weight`) starts at 1.0. If we accidentally applied weight decay to it, what would decay try to do to it over training, and why is that bad?
- A: *(filled in after discussion)*

---

## Step 5 rewrite — `train.py` in Karpathy's build-nanogpt style (+ 5c, 5d)

**What we built**
I asked for `train.py` to follow Karpathy's "Let's reproduce GPT-2 (124M)" video so I can follow it. The whole training script is now a top-to-bottom script:
- `DataLoaderLite(B, T, split, data_dir)`: reads `train.bin` **in order**. `buf = tokens[pos : pos + B*T + 1]`, `x = buf[:-1].view(B,T)`, `y = buf[1:].view(B,T)`, then `pos += B*T`, and it wraps to 0 at the end.
- `GPT.configure_optimizers(...)` (in `train_gpt2.py`): AdamW, decay on 2D params only, fused on CUDA.
- `get_lr(it)`: warmup + cosine, same as the video.
- The loop: eval (val loss + a text sample) every `eval_interval` steps, then `zero_grad`, then `grad_accum` micro-steps (autocast fp16, `loss / grad_accum`, `scaler.scale(loss).backward()`), then `unscale_` → clip to 1.0 → set LR → `scaler.step` → `scaler.update`. It prints `step | loss | lr | norm | dt | tok/sec | mem`.
- Checkpoints every `ckpt_interval` steps: model + optimizer + scaler + step + data position. `--resume` continues from there. Written to `.tmp` first, then `os.replace`, so a crash mid-save can't corrupt the old file.
- Log file `log_<run>.txt` with `step train loss` / `step val loss` lines, for plots later.

**Differences from the video (each one forced by our plan)**
| Video | Ours | Why |
|---|---|---|
| bf16 autocast, no scaler | fp16 autocast + `GradScaler` | T4 has no bf16. fp16 gradients can underflow to 0, so the scaler multiplies the loss up first. |
| `.npy` shards loaded into RAM | one `train.bin` memmap | our Step 2 format |
| saves checkpoints, no resume | full resume (optimizer, scaler, data position) | Kaggle sessions can cut off |
| DDP (8 GPUs), `torch.compile`, TF32 | none | 1 T4. TF32 needs Ampere GPUs. Compile skipped for now, to keep the A/B/C speed comparison simple. |
| HellaSwag eval | val loss only | not in our plan |

**Test (CPU, toy config, 100 steps, 6 s)**
- train loss 10.84 → 8.29, val loss 10.83 → 8.32 (start ≈ ln(50257) = 10.82 ✓)
- sample at step 0: random junk → step 99: `"... for the as to - our: the.: is to from: the can for, the., the the..."` (common words, no grammar yet)
- **Resume test:** killed right after the step-49 checkpoint, resumed at 50, final loss **8.288003 = identical** to the uninterrupted run.

**Trade-off vs. Step 5a (be honest)**
Reading in order means **no shuffling**: batches follow the dataset's own row order. It's still fair, since A/B/C/D get exactly the same batches in the same order, and every token is seen once. If the rows were sorted by topic, though, the train loss curve would be bumpier. Karpathy accepts the same trade-off with FineWeb shards.

**Gotchas**
- `loss / grad_accum_steps`: `backward()` *adds* gradients across micro-steps. Without dividing, the gradient would be 4× too big (a sum instead of a mean).
- `scaler.unscale_(optimizer)` must come **before** `clip_grad_norm_`, otherwise we'd clip the scaled-up gradients.
- `torch.cuda.synchronize()` before the timer: GPU calls return immediately, so without it `dt` would only measure how fast Python *queued* the work.
- `torch.load(..., weights_only=False)`: new PyTorch versions refuse to load normal Python values by default. It's our own file, so this is safe.
- `get_lr` at step 0 = `max_lr * 1/warmup` (not 0), so the first step isn't wasted.

**What comes next**
Step 6: the official smoke test. Overfit a single batch (loss should go to ~0), and explain why that test matters. Then Step 7: Kaggle.

**My check question and the correct answer**
- Q: In the micro-step loop, what would go wrong if we forgot `loss = loss / grad_accum_steps`, but everything else stayed the same?
- A: *(Skipped by me, answer given by Claude.)* The gradient becomes the **sum** over 4 micro-batches, so 4× too big. With plain SGD, that's a 4× bigger step. With AdamW it mostly cancels out, because Adam divides the step by the gradient's own size. What really breaks: (1) gradient clipping sees a 4× bigger norm, so it clips much more often (like a 4× tighter limit), and (2) the printed loss is 4× the real one.

---

## Step 6 — Smoke test: overfit one batch (`tests/test_train.py`)

**What we built**
`test_overfit_one_batch()`: toy model (3.3M params), **one** fixed batch (8 × 64 = 512 tokens from the start of `train.bin`), 300 steps of plain AdamW (lr 1e-3, no weight decay), the same x, y every step.
Result (13 s on CPU): loss 10.84 → 5.38 (50) → 0.79 (150) → 0.20 (200) → **0.06** (299). Next-token accuracy on the batch: **99.8%**.
Also the Step 5 toy run: 100 normal steps, train 10.84 → 8.29, val 10.83 → 8.32, resume identical.

**Why we did it**
A 3.3M-param model must be able to memorize 512 tokens. If it can't, something in model → loss → backward → optimizer is broken. Finding that on a laptop takes 13 seconds; finding it on Kaggle costs hours of GPU quota.

**Alternatives and why not**
- *Only the toy run (loss drops):* not enough. Learning which tokens are common, with no context at all, already drops the loss from 10.8 to ~7.5. A broken attention would still pass.
- *Just launch Run A:* bugs show up hours later.

**Gotchas**
- This test does **not** catch future leaks. With `y = x` or no causal mask, it would also reach ~0. That's the job of the causality test from 4b. The three tests cover each other: causality (no cheating) + overfit (can learn from context) + toy run (whole pipeline incl. fp16 path, eval, checkpoints).
- Weight decay is off here on purpose: we *want* memorization.
- Overfitting is the goal *only* in this test. In real training, val loss is what counts.

**What comes next**
First git commit, then Step 7: Kaggle notebook (clone repo, HF token from Kaggle Secrets, build the full 331M-token data, `python train.py --run A`).

**My check question and the correct answer**
- Q: If this test got stuck at loss ≈ 6 and never went lower, name two possible bugs.
- A: *(Skipped by me, answer given by Claude.)* Loss ≈ 6 is about what you get from "which token usually follows this one", with no wider context. So: (1) attention is broken, so tokens can't use earlier context (e.g. the mask blocks everything except the token itself, or the attention output never gets added to the residual stream). (2) Some weights never get updated (e.g. they're missing from the optimizer's param groups, or the LR is far too small).

---

## Step 7 — Kaggle runner (`kaggle_run.ipynb`) + Run A

**What we built**
- `train.py`: new `--data_dir` flag, so the data can live in an attached Kaggle Dataset (`/kaggle/input/...`, read-only) instead of `./data`.
- `kaggle_run.ipynb`, 6 code cells: settings (`RUN`, `PREPARE_ONLY`) → clone repo + `pip install tiktoken` → find `train.bin` under `/kaggle/input`, otherwise build it with `prepare_data.py` (HF token from Kaggle Secrets) → copy an attached older checkpoint and add `--resume` → `python -u train.py ...` → plot train/val loss, print final val loss and perplexity.
- Workflow: (1) CPU version with `PREPARE_ONLY = True` builds the data → Output → New Dataset. (2) GPU T4 version attaches the dataset and trains. (3) If cut off: attach the previous version's output and run again. It resumes by itself.

**Why we did it**
Tokenizing 331M tokens takes a while. Doing it once, on a CPU session (no GPU quota used), and saving it as a Dataset means every run (A, B, C, D, every resume) reads **byte-identical** data. That's the fair-comparison rule, enforced by the file itself instead of by trusting that the seed reproduces the same split.

**Alternatives and why not**
- *Rebuild the data in every session:* simpler, but costs GPU time on each run and resume, and you have to trust that streaming + seed give the same bytes every time.
- *Write the code in the notebook:* the notebook would drift away from the tested code on GitHub. Thin notebook = the same `train.py` that passed the local tests.
- *Use `/kaggle/working/data` from the same session:* lost when the session ends unless saved as output, so you'd rebuild it anyway.

**Gotchas**
- **Internet** must be on in notebook settings (git clone, pip, HF download).
- `python -u`: without it, the training log only shows up in big chunks.
- Pick **GPU T4** (×2 is fine, we only use one). P100 has no tensor cores, so fp16 is much slower there.
- Checkpoints are saved at steps 499, 999, 1499, ... A cut-off loses up to 499 steps.
- After a resume, the log has a few steps twice (from after the last checkpoint). The plot cell keeps the last value per step.
- Local check: `train.py --run toy --data_dir data --out_dir <tmp> --max_steps 60` → val 10.83 → 9.07, and the plot cell's log parsing works.

**Run A results**
*(fill in after the Kaggle run: final val loss, perplexity, tok/sec, peak memory, wall time)*

**What comes next**
Step 8: sparse attention. First a masked reference version, then the block-sparse sliding window that really skips the work.

**My check question and the correct answer**
- Q: Kaggle kills the session at step 1,730. At which step does the resumed run start, and how many steps of work are lost?
- A: *(filled in after discussion)*


---

## Step 8 — Sparse attention: block-sparse sliding window (`train_gpt2.py`, `benchmark.py`)

**What we built**
- `model.py`: the attention call moved into its own method, `CausalSelfAttention.attend()`. Nothing else changed.
- `train_gpt2.py`:
  - `window_mask` + `sliding_window_reference`: masked T×T version, **reference only**.
  - `sliding_window_attention`: the real one. Cut into blocks of 64, give block b the keys of blocks b-1 and b, then attention per block with a small `(nb, 64, 128)` mask. Optional global tokens.
  - `SlidingWindowAttention`: subclass that overrides only `attend()`.
  - `Block` picks the attention class from `config.attn_type`.
- `tests/test_model.py`: fast == reference (outputs and gradients, with padding and global tokens), and full window == dense causal.
- `benchmark.py`: one attention layer, fwd + bwd, T = 256 / 1024 / 2048: dense reference vs dense SDPA vs sliding.

**Why we did it**
Dense attention does T×T work, so doubling the context makes attention 4× more expensive. Sliding window does T × ~128 work, so it only grows linearly. Run B checks whether we lose quality for that.

**Alternatives and why not**
- *Full attention + mask:* computes every score, then throws most away. Saves nothing. We keep it only as the reference.
- *Per-token sliding window (every token sees exactly the last 128):* nicer pattern, but it can't be done with plain reshapes. You need a custom kernel (FlexAttention / Triton). Block windows give the same idea with plain PyTorch ops.
- *Hand-written softmax inside the blocks:* would make B look slow just because run A uses the fused SDPA kernel. Same kernel for both = fair speed comparison.

**Gotchas**
- At T=256 the saving is small. Sliding sees on average 80 keys per query versus 128 for dense causal, and attention is a small part of the model's total compute (the MLPs and the 50257-wide output layer dominate). So **run B at 256 will not be noticeably faster** and may be a bit worse in loss (less context). The real win is at 1024–2048 (94 vs 512–1024 keys).
- On CPU, sliding is slower than dense at 256 (8.7 vs 10.9 ms) because of the extra pad/cat/mask work. At 2048 it's faster (67 vs 101 ms). Real numbers have to come from the T4.
- Dense SDPA on the T4 already doesn't store T×T (memory-efficient kernel). So the big **memory** saving is vs the naive reference. Vs SDPA, the saving is mostly **compute**.
- `n_global = 0` for run B on purpose. Distances inside a window are at most 127, at train and at test time, which is why it can run at 2048 after training at 256. A global token at position 0 would be 2000 positions away at test time, a RoPE distance the model never saw in training.
- Padding queries at the end can attend to real keys, but their outputs are cut off with `[:, :, :T]`, so they don't matter.
- Long-context *evaluation* of a trained model still needs the RoPE cache and the `block_size` assert in `GPT` to allow longer T. That's part of run B's evaluation (Step 9). The benchmark builds its own RoPE cache, so it already works.

**What comes next**
Run `benchmark.py` on the T4 for the real speed/memory numbers. Then Step 9 (run B + long-context eval) or Step 10 (MoE).

**My check question and the correct answer**
- Q: With block = 64 and window = 2, how many keys does the query at position 200 see, and which positions are they?
- A: *(filled in after discussion)*

---

## Step 10a — MoE layer: router, top-k, experts, combine (`MoE` in `train_gpt2.py`)

**What we built**
`MoE(cfg)`: router `Linear(384, 4, bias=False)`, then softmax, then top-k (k=2, renormalized; k=1 keeps the raw prob). Then a loop over the 4 experts: gather the tokens that picked expert e, run the expert on them, multiply by their gate weight, `index_add_` back. It saves `probs` and `top_i` for 10b. It's not connected to `Block` yet.

**Why we did it**
The MLP is 67% of a block's weights and holds much of the stored knowledge. MoE gives the model 4× more MLP weights, but each token only pays for k of them. Run C tests whether more total params at the same per-token compute lowers the loss.

**Alternatives and why not**
- *Dense "soft" mixture (every token through every expert, weighted):* no compute saving at all, so it's just a bigger MLP.
- *Capacity factor + fixed buffers (Switch/GShard):* needed for many GPUs with fixed shapes. On one GPU, gathering per expert is simpler and drops no tokens.
- *Loop over tokens:* thousands of tiny matmuls, very slow. 4 loop steps with one big matmul each is fast.

**Gotchas**
- **Top-1 + renormalize = dead router**: the weight is always 1.0, so the router gradient is 0.000 (we measured it). Top-1 keeps the raw prob.
- `topk` itself has no gradient. The router learns only through the gate weights (and, in 10b, through the aux loss).
- `y.to(out.dtype)`: under fp16 autocast the expert output is fp16 but `out` may be fp32, and `index_add_` needs matching dtypes.
- At random init the load is already uneven (4/4/2/6 of 16 slots). Left alone, this tends to snowball: router collapse, explained in 10b.

**Open decision (for 10b)**
Top-2 with full-width experts is **not** compute-matched with A: 33.5M active params vs 29.9M. Options: (1) half-width experts for top-2 (`expert_hidden_mult = 2`), so 2 × half = 1 normal MLP, compute-matched; (2) keep full width and report it honestly.

**What comes next**
10b: Switch load-balancing loss, connect MoE into every 2nd `Block`, add the aux loss to the training loss, log tokens per expert.

**My check question and the correct answer**
- Q: With 4 experts and top-2, a batch has 64 × 256 = 16,384 tokens. If routing were perfectly balanced, how many tokens would each expert process?
- A: 16,384 x 2 slots / 4 experts = 8,192 each (half the batch). (Skipped by me, answer given by Claude.)

---

## Step 10b — MoE wired in: load-balancing loss, every 2nd block, expert logging

**What we built**
- `MoE.forward`: also computes the Switch load-balancing loss (`self.aux_loss`) and the share of tokens per expert (`self.load`).
- `Block(config, layer)`: uses `MoE` instead of `MLP` in blocks 1, 3, 5 when `use_moe` is on. `GPT` passes the layer index.
- `GPT.forward`: training loss = CE + 0.01 x (sum of the 3 aux losses). In eval mode it's CE only.
- `train.py`: prints `expert load:` after each log line and writes `experts_<run>.txt`.
- `config.py`: run C uses half-width experts (`expert_hidden_mult=2`). New `toy_moe` config for CPU.
- Tests: wiring + param count + train/eval loss difference, and aux loss at balance vs collapse.

**Why we did it**
Without the aux loss the router collapses. A few experts win early, get trained more, get picked even more, and the others die. Then MoE is just a small dense MLP with extra weights nobody uses.

**Decision: half-width experts for run C**
Top-2 with full-width experts uses 33.5M active params per token vs 29.9M for A, so C would get more compute and the comparison isn't fair. With half width, 2 x half = 1 normal MLP: C has 33.5M total but 29.95M active, the same as A. C_k1 keeps full width (1 x full = 1 MLP), also compute-matched, with 40.6M total.
Honest expectation: half-width top-2 adds only 3.5M params, so the gain over B may be small. C_k1 has more total params at the same compute.

**Alternatives and why not**
- *No aux loss, just hope:* router collapse is the normal outcome, not a rare one.
- *Aux loss in the val loss too:* then C's val loss would be about 0.03 higher for a reason unrelated to language modelling, and comparing it with A/B would be unfair.
- *Z-loss / expert-choice routing (newer methods):* they work, but they're more to explain. Switch loss is the standard first method and is easy to explain in one formula.

**Gotchas**
- `frac` (counts) has no gradient. All the push comes through `probs.mean(0)`.
- The train loss printed for C is about 0.03 higher than its CE. Compare runs on **val** loss.
- `expert load` comes from the last micro batch only, so it's a bit noisy from step to step.
- Python <3.12 doesn't allow `f"{"x"}"` (the same quote inside an f-string). Kaggle may be on 3.11, so keep the inner quotes single.

**Results (toy_moe, CPU, 100 steps)**
val 10.84 -> 8.33. Expert load at step 99: `0.25 0.31 0.17 0.27`, so no collapse.

**What comes next**
Train A, B, C on Kaggle (`RUN = "C"` in `kaggle_train.ipynb`), then Step 9 (long-context eval) and Step 13 (results + plots, including expert usage from `experts_C.txt`).

**My check question and the correct answer**
- Q: Expert loads are `[0.70, 0.10, 0.10, 0.10]` and router probs average the same. Is the aux loss above or below 1, and which expert's probability does the gradient push down hardest?
- A: 4 x (0.49 + 0.01 + 0.01 + 0.01) = 2.08, so above 1. Expert 0's, because its gradient is weighted by its big share (0.70).

---

## Fix — CUDA out of memory on the T4 (run A, step 1)

**What happened**
Step 0 peaked at 10.95 GB, then step 1 crashed: `CUDA out of memory. Tried to allocate 3.07 GiB`. That 3.07 GiB is exactly the fp32 logits of one micro batch: 64 x 256 x 50,257 x 4 bytes. The logits, their fp32 copy for the loss, and their gradient are the biggest tensors in the model, bigger than all the weights.

**Fix**
`batch_size` 64 -> 32, `grad_accum` 4 -> 8. Tokens per optimizer step stay 32 x 256 x 8 = 65,536, so the gradient, the LR schedule and the order of the data are the same. Only the peak memory changes (about half for the logits). All runs (A/B/C) use the new setting, so the comparison stays fair.

**Gotchas**
- The real data is 318,889,991 train tokens (not ~331M), so one pass = 4,865 steps.
- Step 0's `dt` (10.8 s) and tok/sec are slow because of CUDA warm-up. Look at later steps for the real speed.

**My check question and the correct answer**
- Q: Why doesn't halving the micro batch change the loss curve, if we also double grad_accum?
- A: Each optimizer step still averages the gradient over the same 65,536 tokens (we divide the loss by grad_accum), so the update is the same up to float rounding.
