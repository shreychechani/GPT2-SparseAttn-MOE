"""Tests for model.py. Run from the repo root: python tests/test_model.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_config  # noqa: E402
from model import CausalSelfAttention, apply_rope, rope_cache  # noqa: E402
from train_gpt2 import MLP  # noqa: E402


def test_rope_distance_only():
    # with RoPE the q.k score should only depend on the distance between positions
    torch.manual_seed(0)
    cos, sin = rope_cache(64, 2048)
    q, k = torch.randn(64), torch.randn(64)

    def score(pq, pk):
        seq = torch.zeros(1, 1, max(pq, pk) + 1, 64)
        Q, K = seq.clone(), seq.clone()
        Q[0, 0, pq], K[0, 0, pk] = q, k
        return apply_rope(Q, cos, sin)[0, 0, pq] @ apply_rope(K, cos, sin)[0, 0, pk]

    assert torch.allclose(score(5, 3), score(1005, 1003), atol=1e-3)
    print("ok  RoPE: score depends only on distance")


def test_attention_shapes_and_causality():
    torch.manual_seed(0)
    m, _ = get_config("A")
    attn = CausalSelfAttention(m).eval()
    cos, sin = rope_cache(m.n_embd // m.n_head, m.block_size)
    x = torch.randn(2, 16, m.n_embd)
    y = attn(x, cos, sin)
    assert y.shape == x.shape, y.shape
    # changing token 10 shouldn't affect outputs before it
    x2 = x.clone()
    x2[:, 10] += 1.0
    y2 = attn(x2, cos, sin)
    assert torch.allclose(y[:, :10], y2[:, :10], atol=1e-5), "future leaked into the past!"
    assert not torch.allclose(y[:, 10:], y2[:, 10:]), "token 10 should affect 10+"
    print(f"ok  attention: {tuple(x.shape)} -> {tuple(y.shape)}, causal")


def test_reference_matches_sdpa():
    torch.manual_seed(0)
    m, _ = get_config("A")
    attn = CausalSelfAttention(m).eval()
    cos, sin = rope_cache(m.n_embd // m.n_head, m.block_size)
    x = torch.randn(2, 16, m.n_embd)
    y_ref = attn(x, cos, sin, use_reference=True)
    y_fast = attn(x, cos, sin)
    diff = (y_ref - y_fast).abs().max().item()
    assert diff < 1e-5, f"reference and SDPA differ by {diff:.2e}"
    print(f"ok  reference attention matches SDPA (max diff {diff:.1e})")


def test_mlp_per_token_and_params():
    torch.manual_seed(0)
    m, _ = get_config("A")
    mlp = MLP(m).eval()
    x = torch.randn(2, 16, m.n_embd)
    y = mlp(x)
    assert y.shape == x.shape, y.shape
    # MLP works on each token separately, so only output 10 should change
    x2 = x.clone()
    x2[:, 10] += 1.0
    changed = (mlp(x2) - y).abs().amax(dim=(0, 2)) > 1e-6
    assert changed.nonzero().flatten().tolist() == [10], changed
    # should match the count from config.estimate_params
    d, n = m.n_embd, sum(p.numel() for p in mlp.parameters())
    expected = (d * 4 * d + 4 * d) + (4 * d * d + d)
    assert n == expected, (n, expected)
    print(f"ok  MLP: {tuple(x.shape)} -> {tuple(y.shape)}, per token, {n:,} params")


if __name__ == "__main__":
    test_rope_distance_only()
    test_attention_shapes_and_causality()
    test_reference_matches_sdpa()
    test_mlp_per_token_and_params()
