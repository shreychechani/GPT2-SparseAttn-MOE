# `train.py` explained

Same structure as Karpathy's build-nanogpt `train_gpt2.py`. Shape letters: **B** batch (64), **T** block_size (256).

Run it: `python train.py --run toy` (CPU test), `--run A` (real), `--resume`, `--out_dir /kaggle/working/checkpoints`, `--data_dir <folder with train.bin>`, `--max_steps N`.

---

## 1. `DataLoaderLite`: reading `train.bin` in order
```python
buf = self.tokens[pos : pos + B*T + 1]     # B*T+1 tokens (one extra for the last target)
buf = torch.from_numpy(buf.astype(np.int64))
x = buf[:-1].view(B, T)                    # inputs  (B, T)
y = buf[1:].view(B, T)                     # targets (B, T), shifted by one
pos += B*T                                 # next batch starts where this one ended
if pos + B*T + 1 > len(tokens): pos = 0    # wrap around at the end
```
- `memmap`: the file is never fully loaded. Each batch reads 2·(B·T+1) bytes.
- `int64`: the embedding and cross-entropy need long ids. uint16 is only for disk.
- Fair comparison: no randomness, so every run gets identical batches.

## 2. Setup
- `get_config(args.run)` → model config + train config.
- device: `auto` → cuda if available, else cpu. `use_fp16` only on cuda.
- `torch.manual_seed(1337)` → same initial weights every time.
- tokens per step = 64 × 256 × 4 = **65,536**. `max_steps` = one pass = len(train) // 65,536 ≈ **5,050** on the full data.

## 3. Optimizer (`GPT.configure_optimizers` in `train_gpt2.py`)
| group | which params | run A |
|---|---|---|
| decay (0.1) | `p.dim() >= 2`: Linear weights + embedding | 25 tensors, 29,915,520 |
| no decay | `p.dim() < 2`: biases + LayerNorm | 50 tensors, 30,720 |

AdamW, betas (0.9, 0.95), eps 1e-8, `fused=True` on CUDA. The tied `wte`/`lm_head` matrix appears once.

## 4. `get_lr(it)`
1. warmup: `max_lr * (it+1) / warmup_steps` (linear up)
2. `it > max_steps`: `min_lr`
3. else cosine: `coeff = 0.5(1 + cos(π · ratio))` goes 1 → 0, `lr = min_lr + coeff (max_lr - min_lr)`

| step | 0 | 199 | 1000 | 2625 | 4000 | 5049 |
|---|---|---|---|---|---|---|
| lr | 5e-6 | 1e-3 | 9.4e-4 | 5.5e-4 | 2e-4 | 1e-4 |

## 5. GradScaler (fp16 only)
fp16 can't represent numbers below ~6e-8, so tiny gradients become 0 ("underflow"). The scaler multiplies the loss by a big number (e.g. 65536) before `backward()`, so gradients stay representable. `unscale_` divides them back before clipping. `scaler.step` skips the update if any gradient is inf/NaN, and `scaler.update` adjusts the scale factor. With `enabled=False` (CPU) every call is a no-op.

## 6. The loop, one step
```
if step % eval_interval == 0:   val loss over eval_iters batches (no_grad) + print a sample
zero_grad
repeat grad_accum (4) times:
    x, y = next_batch()
    with autocast(fp16): logits, loss = model(x, y)
    loss = loss / 4                 # so the 4 backward()s add up to a MEAN
    scaler.scale(loss).backward()   # gradients ADD UP across micro-steps
unscale_  ->  clip_grad_norm_(1.0)  ->  set lr  ->  scaler.step  ->  scaler.update
print step | loss | lr | norm | dt | tok/sec | mem
every ckpt_interval steps: save checkpoint
```
- **Gradient clipping:** if the total gradient length (norm) > 1.0, scale it down to 1.0. One bad batch can't throw the weights far.
- **`norm` in the printout:** a healthy run stays roughly 0.3–1.5. Sudden spikes mean instability.
- **`torch.cuda.synchronize()`:** waits for the GPU, so `dt` and tok/sec are real.

- **MoE runs:** after each log line it prints `expert load: 0.25 0.31 0.17 0.27 | ...`, one group of 4 per MoE layer (blocks 1, 3, 5). Each number is the share of token slots that expert got in the last micro batch. Also written to `experts_<run>.txt` as `step` + 12 numbers, for the expert-usage plot.
- **MoE train loss** includes `0.01 * aux` (about +0.03 for 3 layers). The **val loss** doesn't, because the aux loss is only added in `model.train()` mode. Compare runs on val loss.

## 7. Checkpoint + resume
Saved: `model`, `optimizer` (Adam's running averages), `scaler`, `step`, `data_position`, `run`. Written to `ckpt_<run>.pt.tmp`, then `os.replace` (atomic).
`--resume`: load all of that, set `train_loader.current_position`, start at `step + 1`. The LR comes from `get_lr(step)`, so it continues automatically.
**Verified:** a run killed after step 49 and resumed ends at loss 8.288003, identical to the uninterrupted run.

## 8. Toy run on CPU (100 steps, 6 s)
| step | 0 | 20 | 50 | 99 |
|---|---|---|---|---|
| train loss | 10.84 | 9.98 | 8.96 | 8.29 |
| val loss | 10.83 | (25) 9.77 | 8.78 | 8.32 |

## 9. Smoke test: overfit one batch (`tests/test_train.py`)
One fixed batch, 300 steps, plain AdamW lr 1e-3, no weight decay.

| step | 0 | 50 | 100 | 150 | 200 | 299 |
|---|---|---|---|---|---|---|
| loss | 10.84 | 5.38 | 2.81 | 0.79 | 0.20 | 0.06 |

99.8% next-token accuracy on the batch. It proves the model can learn *from context*. It doesn't prove there are no future leaks (that's the causality test).

