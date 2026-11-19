"""Tests for model.py. Run from the repo root: python tests/test_model.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataclasses import replace  # noqa: E402

from config import get_config  # noqa: E402
from model import CausalSelfAttention, apply_rope, rope_cache  # noqa: E402
from train_gpt2 import MLP, MoE, sliding_window_attention, sliding_window_reference  # noqa: E402
import torch.nn.functional as F  # noqa: E402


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


def test_sliding_matches_reference():
    torch.manual_seed(0)
    for T, block, window, G in [(256, 64, 2, 0), (100, 16, 3, 0), (7, 4, 2, 0), (256, 64, 2, 4), (50, 8, 2, 12)]:
        q, k, v = (torch.randn(2, 3, T, 16, requires_grad=True) for _ in range(3))
        y_fast = sliding_window_attention(q, k, v, block, window, G)
        y_ref = sliding_window_reference(q, k, v, block, window, G)
        diff = (y_fast - y_ref).abs().max().item()
        assert diff < 1e-5, (T, block, window, G, diff)
        # gradients have to match too, or training would differ
        g_fast = torch.autograd.grad(y_fast.sum(), (q, k, v))
        g_ref = torch.autograd.grad(y_ref.sum(), (q, k, v))
        gdiff = max((a - b).abs().max().item() for a, b in zip(g_fast, g_ref))
        assert gdiff < 1e-4, (T, block, window, G, gdiff)
    print(f"ok  sliding window matches the masked reference (out {diff:.1e}, grad {gdiff:.1e})")


def test_sliding_equals_dense_when_window_covers_all():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 128, 16) for _ in range(3))
    y = sliding_window_attention(q, k, v, block=64, window=2)  # 2 blocks of 64 = whole sequence
    y_dense = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    diff = (y - y_dense).abs().max().item()
    assert diff < 1e-5, diff
    print(f"ok  sliding window with full coverage == dense causal (max diff {diff:.1e})")


def test_moe_matches_per_token_loop():
    torch.manual_seed(0)
    m, _ = get_config("C")
    for k in (1, 2):
        moe = MoE(replace(m, moe_top_k=k)).eval()
        x = torch.randn(2, 8, m.n_embd)
        y = moe(x).view(-1, m.n_embd)
        # slow version: one token at a time, only its top k experts
        flat = x.view(-1, m.n_embd)
        for t in range(flat.size(0)):
            p = moe.probs[t]
            idx = p.topk(k).indices
            w = p[idx] / p[idx].sum() if k > 1 else p[idx]
            ref = sum(w[j] * moe.experts[e](flat[t:t + 1])[0] for j, e in enumerate(idx.tolist()))
            assert (y[t] - ref).abs().max() < 1e-5, (k, t)
    print("ok  MoE matches the per-token loop (k=1 and k=2)")


def test_moe_router_gets_gradient_and_params():
    torch.manual_seed(0)
    m, _ = get_config("C")
    for k in (1, 2):
        moe = MoE(replace(m, moe_top_k=k))
        moe(torch.randn(2, 8, m.n_embd)).pow(2).sum().backward()
        g = moe.router.weight.grad
        assert g is not None and g.abs().sum() > 0, f"router got no gradient with k={k}"
    # router + n_experts experts
    d, n = m.n_embd, sum(p.numel() for p in moe.parameters())
    h = m.expert_hidden_mult * d
    expected = d * m.n_experts + m.n_experts * ((d * h + h) + (h * d + d))
    assert n == expected, (n, expected)
    print(f"ok  MoE router gets gradient (k=1 and k=2), {n:,} params")


def test_moe_wired_into_gpt():
    from config import estimate_params
    from train_gpt2 import GPT
    torch.manual_seed(0)
    for run in ("C", "C_k1"):
        m, _ = get_config(run)
        model = GPT(m)
        kinds = [type(b.mlp).__name__ for b in model.transformer.h]
        assert kinds == ["MLP", "MoE"] * 3, kinds
        n = sum(p.numel() for p in model.parameters())
        assert n == estimate_params(m)[0], (n, estimate_params(m))
        # train loss = CE + coef * aux, eval loss = CE only
        x = torch.randint(0, m.vocab_size, (2, 32))
        _, loss_train = model.train()(x, x)
        aux = sum(b.mlp.aux_loss for b in model.transformer.h if isinstance(b.mlp, MoE))
        _, loss_eval = model.eval()(x, x)
        assert torch.allclose(loss_train - loss_eval, m.aux_loss_coef * aux, atol=1e-5)
        print(f"ok  run {run}: MoE in blocks 1,3,5, {n:,} params, aux {aux.item() / 3:.3f} per layer")


def test_aux_loss_punishes_collapse():
    torch.manual_seed(0)
    m, _ = get_config("C")
    moe = MoE(m)
    moe(torch.randn(4, 64, m.n_embd))
    balanced = moe.aux_loss.item()
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[:2, 0] = 50.0  # experts 0 and 1 always win
    x = torch.randn(4, 64, m.n_embd).abs()  # positive, so dim 0 always pushes 0 and 1 up
    moe(x)
    assert moe.load[2:].sum() == 0, moe.load
    collapsed = moe.aux_loss.item()
    assert balanced < 1.1 and collapsed > 1.9, (balanced, collapsed)
    print(f"ok  aux loss: {balanced:.3f} at init, {collapsed:.3f} when 2 experts take everything")


if __name__ == "__main__":
    test_rope_distance_only()
    test_attention_shapes_and_causality()
    test_reference_matches_sdpa()
    test_mlp_per_token_and_params()
    test_sliding_matches_reference()
    test_sliding_equals_dense_when_window_covers_all()
    test_moe_matches_per_token_loop()
    test_moe_router_gets_gradient_and_params()
    test_moe_wired_into_gpt()
    test_aux_loss_punishes_collapse()
