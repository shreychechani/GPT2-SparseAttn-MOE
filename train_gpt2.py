import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig
from model import CausalSelfAttention, rope_cache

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

class Block(nn.Module):
    """Transformer block"""
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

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
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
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
