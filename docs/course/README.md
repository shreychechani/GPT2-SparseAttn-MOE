# Course: build this GPT-2 yourself (type-along notebooks)

Seven notebooks that walk through *your own repo*, in the order you would write it, with every code cell run on real numbers. Style: small steps, a picture or a printout after each one, and a "your turn" before every core idea.

## How to use them (this is the important part)

1. **Do not just read.** Open the notebook in VS Code next to an empty file and type each cell yourself. Typing is where the learning happens.
2. At every **"Your turn"** cell, stop, write your own version, and only then scroll to the solution. If you got it wrong, find out *why* before moving on.
3. Several solutions end in an `assert` or `torch.allclose(...)` against your real repo code. Green means your version matches the file in the repo.
4. Answer each check question out loud before reading the answer. If you can explain it to a friend, you can defend it in your presentation.

## One-time setup in VS Code
```
source .venv/bin/activate
pip install ipykernel matplotlib
```
Then open a notebook, click **Select Kernel**, and pick the `.venv` interpreter. The notebooks add the repo root to `sys.path`, so they import `config`, `model`, `train_gpt2` directly.

## Order

| # | Notebook | You learn | Repo files |
|---|---|---|---|
| 1 | `01_tokens_batches_loss` | tokens, next-token prediction, x/y batches, softmax, cross-entropy, why step-0 loss is about 10.8 | `prepare_data.py`, `train.py` (data part) |
| 2 | `02_attention` | q/k/v, scaling, causal mask, multi-head reshapes | `model.py` |
| 3 | `03_rope` | rotating q and k, why scores depend only on distance | `model.py` |
| 4 | `04_mlp_block_gpt` | MLP, pre-LayerNorm, residuals, Block, GPT, weight tying, init, `generate` | `train_gpt2.py` |
| 5 | `05_training_loop` | accumulation, LR schedule, AdamW groups, fp16 + GradScaler, checkpoint/resume, overfit test | `train.py` |
| 6 | `06_sliding_window` | block-sparse window attention, verified against the slow reference | `train_gpt2.py`, `benchmark.py` |
| 7 | `07_moe` | router, top-k, dispatch, active vs total parameters, load-balancing loss | `train_gpt2.py` (`MoE`), `config.py` |

## Where your repo really stands (checked by running it, see notebook 7, section 7.9)
- **MoE is written and tested, but not connected.** `Block` always builds a plain `MLP`, so "run C" currently trains a dense model. There is no auxiliary loss yet. That is your Step 10b.
- **`attn_type="dsa"` silently falls back to dense attention.** Better to make `Block` raise an error for unknown types.
- **Sliding window saves nothing at T = 256** (notebook 6, section 6.6). The gain shows at 1,024 and 2,048, so run B's long-context test is what matters. Note also that `GPT.forward` asserts `T <= block_size`, which blocks that test until the check is relaxed or `block_size` is raised for evaluation.
- Run A results are not filled in yet.

## From-memory challenge (after notebook 7)
In an empty file, without looking, write: `apply_rope`, `CausalSelfAttention.forward`, `window_mask`, and the MoE dispatch loop. Then diff against the repo. The first time you will miss things; the second time you will not.

## Quick quiz (answers are in the notebooks)
1. Why is the step-0 loss about `ln(50257)`?
2. Why does RoPE rotate only q and k, not v?
3. Why divide the attention scores by `sqrt(head_dim)`?
4. Why do we divide the loss by the number of accumulation steps?
5. Why must you `unscale_` before clipping gradients under fp16?
6. How many keys does the query at position 200 see with block 64, window 2?
7. Why does top-1 routing use the raw probability instead of the renormalised one?
8. What does the load-balancing loss equal when everything collapses onto one expert?
