"""
Training script for all runs (same structure as Karpathy's build-nanogpt).

    python train.py --run toy               # small CPU test
    python train.py --run A                 # real run on the GPU
    python train.py --run A --resume        # continue from the last checkpoint
    python train.py --run A --data_dir /kaggle/input/... --out_dir /kaggle/working/checkpoints
"""
import argparse
import math
import os
import time

import numpy as np
import tiktoken
import torch

from config import get_config
from train_gpt2 import GPT

# -----------------------------------------------------------------------------


class DataLoaderLite:
    def __init__(self, B, T, split, data_dir):
        self.B = B
        self.T = T
        # memmap so the whole file doesn't get loaded into RAM
        self.tokens = np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16, mode="r")
        assert len(self.tokens) > B * T + 1, f"{split}.bin is too small for B={B}, T={T}"
        print(f"{split}: {len(self.tokens):,} tokens, 1 epoch = {len(self.tokens) // (B * T)} batches")
        self.reset()

    def reset(self):
        self.current_position = 0

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position:self.current_position + B * T + 1]
        buf = torch.from_numpy(buf.astype(np.int64)) # uint16 -> int64 for the embedding
        x = buf[:-1].view(B, T) # inputs
        y = buf[1:].view(B, T) # targets (shifted by one)
        self.current_position += B * T
        # if the next batch would go past the end, start again from the beginning
        if self.current_position + (B * T + 1) > len(self.tokens):
            self.current_position = 0
        return x, y

# -----------------------------------------------------------------------------


parser = argparse.ArgumentParser()
parser.add_argument("--run", default="toy")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--out_dir", default=None) # on kaggle: /kaggle/working/checkpoints
parser.add_argument("--data_dir", default=None) # on kaggle: the folder with train.bin / val.bin
parser.add_argument("--max_steps", type=int, default=None) # override, for quick tests
args = parser.parse_args()

mcfg, tcfg = get_config(args.run)
out_dir = args.out_dir or tcfg.out_dir
data_dir = args.data_dir or tcfg.data_dir
os.makedirs(out_dir, exist_ok=True)

device = tcfg.device
if device == "auto":
    device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"using device: {device}")
use_fp16 = device == "cuda" and tcfg.dtype == "float16" # T4 has no bf16, so fp16 + GradScaler

torch.manual_seed(tcfg.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(tcfg.seed)

B = tcfg.batch_size
T = mcfg.block_size
grad_accum_steps = tcfg.grad_accum
total_batch_size = B * T * grad_accum_steps
print(f"total batch size: {total_batch_size:,} tokens => gradient accumulation steps: {grad_accum_steps}")

train_loader = DataLoaderLite(B=B, T=T, split="train", data_dir=data_dir)
val_loader = DataLoaderLite(B=B, T=T, split="val", data_dir=data_dir)

model = GPT(mcfg)
model.to(device)
print(f"run {args.run}: {sum(p.numel() for p in model.parameters()):,} parameters")

max_lr = tcfg.lr
min_lr = tcfg.min_lr
warmup_steps = tcfg.warmup_iters
# default is one full pass over the training data
max_steps = args.max_steps or tcfg.max_iters or len(train_loader.tokens) // total_batch_size


def get_lr(it):
    # 1) linear warmup for warmup_steps steps
    if it < warmup_steps:
        return max_lr * (it + 1) / warmup_steps
    # 2) after max_steps, stay at min_lr
    if it > max_steps:
        return min_lr
    # 3) in between, cosine decay down to min_lr
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # starts at 1, goes to 0
    return min_lr + coeff * (max_lr - min_lr)


optimizer = model.configure_optimizers(weight_decay=tcfg.weight_decay, learning_rate=max_lr,
                                       betas=(tcfg.beta1, tcfg.beta2), device_type=device)
# scales the loss up so small fp16 gradients don't round to 0 (does nothing if disabled)
scaler = torch.amp.GradScaler(device, enabled=use_fp16)

# resume from checkpoint
ckpt_path = os.path.join(out_dir, f"ckpt_{args.run}.pt")
start_step = 0
if args.resume and os.path.exists(ckpt_path):
    # weights_only=False because the file also has normal python values, it's our own file
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    train_loader.current_position = ckpt["data_position"]
    start_step = ckpt["step"] + 1
    print(f"resumed from {ckpt_path} at step {start_step}")

log_file = os.path.join(out_dir, f"log_{args.run}.txt")
expert_file = os.path.join(out_dir, f"experts_{args.run}.txt") # MoE runs only
if start_step == 0:
    open(log_file, "w").close() # start a fresh log
    if mcfg.use_moe:
        open(expert_file, "w").close()
enc = tiktoken.get_encoding("gpt2")

for step in range(start_step, max_steps):
    t0 = time.time()
    last_step = (step == max_steps - 1)

    # once in a while evaluate the validation loss
    if step % tcfg.eval_interval == 0 or last_step:
        model.eval()
        val_loader.reset()
        with torch.no_grad():
            val_loss_accum = 0.0
            for _ in range(tcfg.eval_iters):
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_fp16):
                    logits, loss = model(x, y)
                val_loss_accum += loss.detach() / tcfg.eval_iters
        print(f"validation loss: {val_loss_accum.item():.4f}")
        with open(log_file, "a") as f:
            f.write(f"{step} val {val_loss_accum.item():.4f}\n")

        # also print a sample to see how the model is doing
        idx = torch.tensor([enc.encode("Hello, I'm a language model,")], device=device)
        out = model.generate(idx, 32, top_k=50)
        print("sample:", repr(enc.decode(out[0].tolist())))

    # training step
    model.train()
    optimizer.zero_grad()
    loss_accum = 0.0
    for micro_step in range(grad_accum_steps):
        x, y = train_loader.next_batch()
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_fp16):
            logits, loss = model(x, y)
        # divide so the gradients add up to the mean over the whole batch, not the sum
        loss = loss / grad_accum_steps
        loss_accum += loss.detach()
        scaler.scale(loss).backward()
    scaler.unscale_(optimizer) # undo the scaling before clipping
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
    # set the learning rate for this step
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    scaler.step(optimizer)
    scaler.update()
    if device == "cuda":
        torch.cuda.synchronize() # wait for the gpu to finish before timing
    t1 = time.time()
    dt = t1 - t0
    tokens_per_sec = total_batch_size / dt

    if step % tcfg.log_interval == 0 or last_step:
        mem = f" | mem: {torch.cuda.max_memory_allocated() / 1024**3:.2f}GB" if device == "cuda" else ""
        print(f"step {step:5d} | loss: {loss_accum.item():.6f} | lr {lr:.4e} | norm: {norm:.4f} "
              f"| dt: {dt*1000:.2f}ms | tok/sec: {tokens_per_sec:.2f}{mem}")
        with open(log_file, "a") as f:
            f.write(f"{step} train {loss_accum.item():.6f}\n")
        if mcfg.use_moe:
            # share of tokens each expert got (last micro batch), one group per MoE layer
            loads = [b.mlp.load.tolist() for b in model.transformer.h if hasattr(b.mlp, "load")]
            print("expert load:", " | ".join(" ".join(f"{p:.2f}" for p in layer_loads) for layer_loads in loads))
            with open(expert_file, "a") as f:
                f.write(f"{step} " + " ".join(f"{p:.4f}" for layer_loads in loads for p in layer_loads) + "\n")

    # save a checkpoint so a kaggle cut-off doesn't lose everything
    if (step + 1) % tcfg.ckpt_interval == 0 or last_step:
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "data_position": train_loader.current_position,
            "run": args.run,
        }
        # write to a temp file first so a crash mid-save can't corrupt the old checkpoint
        torch.save(checkpoint, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
        print(f"saved checkpoint at step {step}")
