import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig
from model import CausalSelfAttention, rope_cache

def window_mask(T, block, window, n_global=0, device=None):
    i = torch.arange(T, device=device).view(-1, 1)  # query positions
    j = torch.arange(T, device=device).view(1, -1)  # key positions
    near = (j // block) >= (i // block) - (window - 1)  # own block or the previous ones
    return (j <= i) & (near | (j < n_global))  # (T, T), True = can look

def sliding_window_reference(q, k, v, block, window, n_global=0):
    # REFERENCE ONLY: full T x T then mask, saves nothing. used to check the fast one
    T, hd = q.size(-2), q.size(-1)
    att = q @ k.transpose(-2, -1) / hd**0.5  # (B, nh, T, T)
    att = att.masked_fill(~window_mask(T, block, window, n_global, q.device), float("-inf"))
    return F.softmax(att, dim=-1) @ v  # (B, nh, T, hd)

def sliding_window_attention(q, k, v, block, window, n_global=0):
    B, nh, T, hd = q.shape
    pad = (-T) % block  # pad T up to a multiple of block
    if pad:
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
    nb = (T + pad) // block  # number of blocks

    # cut into blocks: (B, nh, T, hd) -> (B*nh, nb, block, hd)
    qb, kb, vb = (t.reshape(B * nh, nb, block, hd) for t in (q, k, v))
    # empty blocks in front so block 0 also has "previous" blocks
    kf = F.pad(kb, (0, 0, 0, 0, window - 1, 0))  # (B*nh, nb+window-1, block, hd)
    vf = F.pad(vb, (0, 0, 0, 0, window - 1, 0))
    # block b gets the keys of blocks b-window+1 .. b side by side
    kw = torch.cat([kf[:, i:i + nb] for i in range(window)], dim=2)  # (B*nh, nb, window*block, hd)
    vw = torch.cat([vf[:, i:i + nb] for i in range(window)], dim=2)

    # mask per window, only (nb, block, window*block) instead of (T, T)
    qpos = torch.arange(nb * block, device=q.device).view(nb, block, 1)
    start = (torch.arange(nb, device=q.device) - (window - 1)) * block  # first key pos of each window
    kpos = start.view(nb, 1, 1) + torch.arange(window * block, device=q.device)
    mask = (kpos >= 0) & (kpos <= qpos)  # drop the empty blocks and the future

    if n_global:
        G = min(n_global, T)
        g = torch.arange(G, device=q.device)
        g_ok = (g <= qpos) & (g < start.view(nb, 1, 1))  # skip ones already in the window
        kg = k[:, :, :G].reshape(B * nh, 1, G, hd).expand(-1, nb, -1, -1)  # same first G keys for every block
        vg = v[:, :, :G].reshape(B * nh, 1, G, hd).expand(-1, nb, -1, -1)
        kw, vw = torch.cat([kg, kw], dim=2), torch.cat([vg, vw], dim=2)
        mask = torch.cat([g_ok, mask], dim=-1)  # (nb, block, G + window*block)

    # normal attention inside each block, mask broadcasts over B*nh
    y = F.scaled_dot_product_attention(qb, kw, vw, attn_mask=mask)  # (B*nh, nb, block, hd)
    return y.reshape(B, nh, nb * block, hd)[:, :, :T]  # drop the padding

class SlidingWindowAttention(CausalSelfAttention):
    # same weights as dense, only the attention pattern changes
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.block, self.window, self.n_global = cfg.attn_block, cfg.window_blocks, cfg.n_global

    def attend(self, q, k, v, use_reference=False):
        f = sliding_window_reference if use_reference else sliding_window_attention
        return f(q, k, v, self.block, self.window, self.n_global)

class MLP(nn.Module):

    def __init__(self, cfg: ModelConfig, hidden=None):
        super().__init__()
        hidden = hidden or 4 * cfg.n_embd
        self.c_fc = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias) #expand
        self.gelu = nn.GELU(approximate="tanh")  # same GELU version as GPT-2
        self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias) #shrink
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class MoE(nn.Module):
    # router picks top_k of n_experts MLPs for each token
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.top_k = cfg.moe_top_k
        self.router = nn.Linear(cfg.n_embd, cfg.n_experts, bias=False)  # one score per expert
        hidden = cfg.expert_hidden_mult * cfg.n_embd
        self.experts = nn.ModuleList([MLP(cfg, hidden) for _ in range(cfg.n_experts)])

    def forward(self, x):
        B, T, C = x.shape
        x = x.view(-1, C)  # (N, C), N = B*T tokens
        probs = F.softmax(self.router(x), dim=-1)  # (N, E)
        top_p, top_i = probs.topk(self.top_k, dim=-1)  # (N, k) best experts per token
        if self.top_k > 1:
            top_p = top_p / top_p.sum(-1, keepdim=True)  # k weights sum to 1
        # top_k = 1 keeps the raw prob, else the weight is always 1 and the router gets no gradient

        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            tok, slot = (top_i == e).nonzero(as_tuple=True)  # tokens that picked expert e
            if tok.numel() == 0:
                continue
            y = expert(x[tok]) * top_p[tok, slot, None]  # (n_e, C) only the tokens sent here
            out.index_add_(0, tok, y.to(out.dtype))  # add back at their original rows
        self.probs, self.top_i = probs, top_i  # kept for the aux loss and logging

        # switch load balancing loss: E * sum(fraction of tokens to e * mean prob of e)
        E = probs.size(-1)
        frac = torch.bincount(top_i.flatten(), minlength=E).float() / top_i.numel()  # (E,) no gradient
        self.aux_loss = E * (frac * probs.mean(0)).sum()  # 1.0 when perfectly balanced
        self.load = frac  # share of tokens per expert, for logging
        return out.view(B, T, C)

class Block(nn.Module):
    """Transformer block"""
    def __init__(self, config, layer=0):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        attn_cls = SlidingWindowAttention if config.attn_type == "sliding" else CausalSelfAttention
        self.attn = attn_cls(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        use_moe = config.use_moe and layer % config.moe_every == config.moe_every - 1  # blocks 1, 3, 5
        self.mlp = MoE(config) if use_moe else MLP(config)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln_1(x), cos, sin)
        x = x + self.mlp(self.ln_2(x))
        return x

class GPT(nn.Module):

    def __init__(self,config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd), # token embedding  # no wpe bcz of RoPE
            h = nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
            ln_f = nn.LayerNorm(config.n_embd, bias=config.bias), # final layer norm
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False) # vector -> logits
        self.transformer.wte.weight = self.lm_head.weight # weight tying

        # rope tables (no wpe, positions come from rope)
        cos, sin = rope_cache(config.n_embd // config.n_head, config.block_size, config.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init_weights)
        # smaller init for c_proj since they add into the residual
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * config.n_layer) ** 0.5)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        assert T <= self.config.block_size, "sequence longer than block_size"
        x = self.transformer.wte(idx) # (B, T) -> (B, T, C)
        for block in self.transformer.h:
            x = block(x, self.cos, self.sin)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x) # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            # aux loss only while training, so val loss stays plain CE and runs compare fairly
            if self.config.use_moe and self.training:
                aux = sum(b.mlp.aux_loss for b in self.transformer.h if isinstance(b.mlp, MoE))
                loss = loss + self.config.aux_loss_coef * aux
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # decay only 2D params (weights + embedding), not biases and layernorms
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for p in param_dict.values() if p.dim() >= 2]
        nodecay_params = [p for p in param_dict.values() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        use_fused = device_type == "cuda" # fused adamw is faster, cuda only
        print(f"using fused AdamW: {use_fused}")
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, eps=1e-8, fused=use_fused)
        return optimizer

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:] # crop to context length
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature # only last position
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf") # keep top k only
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1) # (B, 1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


if __name__ == "__main__":
    import tiktoken
    from config import get_config

    torch.manual_seed(0)
    cfg, _ = get_config("A")
    model = GPT(cfg).eval()
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")

    enc = tiktoken.get_encoding("gpt2")
    idx = torch.tensor([enc.encode("The capital of France is")])
    out = model.generate(idx, 15, top_k=50)
    print(enc.decode(out[0].tolist()))
