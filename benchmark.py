import argparse
import time

import torch

from config import get_config
from model import CausalSelfAttention, rope_cache
from train_gpt2 import SlidingWindowAttention, window_mask


def run(layer, x, cos, sin, ref, device, use_fp16):
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_fp16):
        y = layer(x, cos, sin, use_reference=ref)
    y.float().sum().backward()


def bench(layer, cfg, device, use_fp16, args, T, ref=False):
    x = torch.randn(args.batch, T, cfg.n_embd, device=device, requires_grad=True)
    cos, sin = rope_cache(cfg.n_embd // cfg.n_head, T, cfg.rope_base, device)
    run(layer, x, cos, sin, ref, device, use_fp16)  # warmup
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(args.iters):
        run(layer, x, cos, sin, ref, device, use_fp16)
    if device == "cuda":
        torch.cuda.synchronize()
    ms = (time.time() - t0) / args.iters * 1000
    mem = torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else float("nan")
    return ms, mem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", default="256,1024,2048")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = device == "cuda"
    print(f"device: {device}, batch {args.batch}, fwd + bwd of one attention layer")

    cfg, _ = get_config("B")
    torch.manual_seed(0)
    dense = CausalSelfAttention(cfg).to(device)
    sliding = SlidingWindowAttention(cfg).to(device)
    sliding.load_state_dict(dense.state_dict())  # same weights for both

    print(f"{'T':>5} | {'version':<16} | {'ms':>8} | {'peak MB':>8} | avg keys per query")
    for T in map(int, args.lengths.split(",")):
        dense_keys = (T + 1) / 2  # causal: query i sees i+1 keys
        sliding_keys = window_mask(T, cfg.attn_block, cfg.window_blocks, cfg.n_global).sum(1).float().mean().item()
        rows = [
            ("dense reference", dense, True, dense_keys),  # full T x T matrix in memory
            ("dense SDPA", dense, False, dense_keys),       # run A
            ("sliding", sliding, False, sliding_keys),      # run B
        ]
        for name, layer, ref, keys in rows:
            ms, mem = bench(layer, cfg, device, use_fp16, args, T, ref)
            print(f"{T:>5} | {name:<16} | {ms:8.2f} | {mem:8.1f} | {keys:.0f}")


if __name__ == "__main__":
    main()
