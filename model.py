"""
Model parts: RoPE and causal self-attention. The full model is in train_gpt2.py.
Shape notation: B = batch, T = sequence length, C = n_embd,
nh = number of heads, hd = head dim.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


# RoPE  
def rope_cache(head_dim, max_len, base=10000.0, device=None):
    """Precompute cos/sin for every (position, pair). Returns two (T, hd/2) tensors."""
    assert head_dim % 2 == 0, "head_dim must be even for RoPE"
    pair = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    speed = base ** (-pair / head_dim)   # first pair rotates fastest, last pair slowest
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    angle = torch.outer(pos, speed)      # (T, hd/2)
    return angle.cos(), angle.sin()


def apply_rope(x, cos, sin):
    """Rotate each pair of numbers in x by its position's angle. x: (B, nh, T, hd)"""
    T = x.size(-2)
    cos, sin = cos[:T].to(x.dtype), sin[:T].to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]  # even / odd dims, (B, nh, T, hd/2)
    # 2D rotation of each (x1, x2) pair
    r1 = x1 * cos - x2 * sin
    r2 = x1 * sin + x2 * cos
    # interleave back: (B, nh, T, hd/2, 2) -> (B, nh, T, hd)
    return torch.stack((r1, r2), dim=-1).flatten(-2)


# Attention
def causal_attention_reference(q, k, v):
    """q, k, v: (B, nh, T, hd) -> (B, nh, T, hd)
    """
    T, hd = q.size(-2), q.size(-1)
    att = q @ k.transpose(-2, -1) / hd**0.5   # (B, nh, T, T), scaled so softmax doesn't saturate
    # causal mask: position i can only look at j <= i
    allowed = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    att = att.masked_fill(~allowed, float("-inf"))  # -inf so it becomes 0 after softmax
    att = F.softmax(att, dim=-1)              # normalize over keys
    return att @ v                            # (B, nh, T, hd)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # one linear for q, k, v together (faster than three separate ones)
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, use_reference=False):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)  # each (B, T, C)
        # split into heads: (B, T, C) -> (B, nh, T, hd)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # RoPE goes on q and k only
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        y = self.attend(q, k, v, use_reference)  # (B, nh, T, hd)
        # merge heads: (B, nh, T, hd) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)

    def attend(self, q, k, v, use_reference=False):  # sparse versions only replace this
        if use_reference:
            return causal_attention_reference(q, k, v)
        # fused kernel, same result but doesn't store the T x T matrix
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0)
