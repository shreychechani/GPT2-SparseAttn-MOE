"""
Model and training configs for runs A/B/C/D, plus a small "toy" config for CPU.
Every run is made from run A with replace(), changing only one thing.

    python config.py    # prints each run and its parameter count
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)  # frozen so a config can't be changed by mistake
class ModelConfig:
    vocab_size: int = 50257  # GPT-2 tokenizer
    block_size: int = 256    # context length
    n_layer: int = 6
    n_head: int = 6          # head_dim = 384 / 6 = 64
    n_embd: int = 384
    dropout: float = 0.0     # not needed, we only see most tokens once
    bias: bool = True        # GPT-2 uses biases
    rope_base: float = 10000.0

    # attention type, used in runs B and D
    attn_type: str = "dense"   # "dense", "sliding" or "dsa"
    attn_block: int = 64       # sliding window: block size
    window_blocks: int = 2     # sliding window: current block + previous one
    n_global: int = 0          # sliding window: number of global tokens
    dsa_top_k: int = 64        # dsa: how many tokens each query picks
    dsa_index_heads: int = 4   # dsa: indexer heads
    dsa_index_dim: int = 32    # dsa: indexer head dim

    # mixture of experts, used in runs C and D
    use_moe: bool = False
    n_experts: int = 4
    moe_top_k: int = 2
    moe_every: int = 2         # MoE in every 2nd block
    expert_hidden_mult: int = 4
    aux_loss_coef: float = 0.01  # load balancing loss weight


@dataclass(frozen=True)
class TrainConfig:
    # tokens per step = 32 * 256 * 8 = 65,536, so one epoch is about 4,865 steps
    # (64 x 4 ran out of memory on the T4: the 50257-wide logits alone are 3 GB)
    batch_size: int = 32
    grad_accum: int = 8
    max_iters: int | None = None  # None means one full pass over the data

    # AdamW
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # eval / checkpoints / logging
    eval_interval: int = 250
    eval_iters: int = 50
    ckpt_interval: int = 500
    log_interval: int = 10

    seed: int = 1337
    device: str = "auto"       # cuda if available, otherwise cpu
    dtype: str = "float16"     # T4 doesn't support bf16
    data_dir: str = "data"
    out_dir: str = "checkpoints"


_A = ModelConfig()
_TRAIN = TrainConfig()

RUNS = {
    "A":    (_A, _TRAIN),                                              # dense baseline
    "B":    (replace(_A, attn_type="sliding"), _TRAIN),                # + sparse attention
    # top-2 with half-width experts: 2 x half = 1 normal MLP, same compute per token as A
    "C":    (replace(_A, attn_type="sliding", use_moe=True, expert_hidden_mult=2), _TRAIN),
    "C_k1": (replace(_A, attn_type="sliding", use_moe=True, moe_top_k=1), _TRAIN),  # 1 x full width
    "D":    (replace(_A, attn_type="dsa", use_moe=True, expert_hidden_mult=2), _TRAIN),  # DSA instead of sliding
    # small config for testing on CPU (vocab has to stay the same as the tokenizer)
    "toy":  (replace(_A, block_size=64, n_layer=2, n_head=4, n_embd=64, attn_block=16),
             replace(_TRAIN, batch_size=8, grad_accum=1, max_iters=100, warmup_iters=10,
                     eval_interval=25, eval_iters=5, ckpt_interval=50, device="cpu",
                     dtype="float32")),
}
RUNS["toy_moe"] = (replace(RUNS["toy"][0], attn_type="sliding", use_moe=True, expert_hidden_mult=2),
                   RUNS["toy"][1])  # toy version of run C


def get_config(name):
    if name not in RUNS:
        raise ValueError(f"Unknown run {name!r}; choose from {list(RUNS)}")
    return RUNS[name]


def estimate_params(m: ModelConfig):
    """Count parameters by hand. Returns (total, active per token).
    They're only different for MoE. Doesn't include the DSA indexer yet."""
    d, b = m.n_embd, int(m.bias)
    ln = d + b * d                                     # weight + bias
    attn = (d * 3 * d + b * 3 * d) + (d * d + b * d)   # c_attn + c_proj
    h = m.expert_hidden_mult * d if m.use_moe else 4 * d
    mlp_dense = (d * 4 * d + b * 4 * d) + (4 * d * d + b * d)
    expert = (d * h + b * h) + (h * d + b * d)
    router = d * m.n_experts

    total = active = 0
    for i in range(m.n_layer):
        base = 2 * ln + attn
        if m.use_moe and i % m.moe_every == m.moe_every - 1:  # blocks 1, 3, 5
            total += base + router + m.n_experts * expert
            active += base + router + m.moe_top_k * expert
        else:
            total += base + mlp_dense
            active += base + mlp_dense
    # token embedding + final layernorm. RoPE has no params and the
    # output head is tied to the embedding, so nothing extra for those.
    emb = m.vocab_size * d + ln
    return total + emb, active + emb


if __name__ == "__main__":
    print(f"{'run':7s} {'attn':8s} {'MoE':>5s} {'total params':>14s} {'active/token':>14s}")
    for name, (m, t) in RUNS.items():
        total, active = estimate_params(m)
        moe = f"k={m.moe_top_k}" if m.use_moe else "-"
        print(f"{name:7s} {m.attn_type:8s} {moe:>5s} {total:>14,} {active:>14,}")
