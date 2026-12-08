"""Smoke test: the model should be able to memorize one batch.
Run from the repo root: python tests/test_train.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_config  # noqa: E402
from train_gpt2 import GPT  # noqa: E402


def test_overfit_one_batch(steps=300):
    torch.manual_seed(1337)
    mcfg, tcfg = get_config("toy")
    B, T = tcfg.batch_size, mcfg.block_size

    # one fixed batch from the start of train.bin (or random tokens if data isn't prepared yet)
    if os.path.exists("data/train.bin"):
        tokens = np.memmap("data/train.bin", dtype=np.uint16, mode="r")
        buf = torch.from_numpy(tokens[:B * T + 1].astype(np.int64))
    else:
        buf = torch.randint(0, mcfg.vocab_size, (B * T + 1,))
    x, y = buf[:-1].view(B, T), buf[1:].view(B, T)

    model = GPT(mcfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3) # no decay, we want it to memorize

    for step in range(steps):
        optimizer.zero_grad()
        logits, loss = model(x, y) # same x, y every time
        loss.backward()
        optimizer.step()
        if step == 0:
            first = loss.item()
        if step % 50 == 0 or step == steps - 1:
            print(f"step {step:3d} | loss {loss.item():.4f}")

    # it should also predict the batch correctly now
    acc = (logits.argmax(dim=-1) == y).float().mean().item()
    print(f"next-token accuracy on the batch: {acc:.1%}")
    assert first > 10, "starting loss should be around ln(50257) = 10.8"
    assert loss.item() < 0.1, f"couldn't memorize one batch, loss is still {loss.item():.3f}"
    print(f"ok  overfit one batch: {first:.2f} -> {loss.item():.4f}")


if __name__ == "__main__":
    test_overfit_one_batch()
