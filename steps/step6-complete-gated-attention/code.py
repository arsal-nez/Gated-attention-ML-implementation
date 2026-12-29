"""Step 6 — Complete Gated Attention (self-contained solution).

Assembles the full `GatedGPT`: token + position embeddings, a stack of pre-LN
blocks (gated self-attention + MLP), final norm, and a weight-tied LM head.
The single `use_gate` switch toggles the whole model between the baseline and
the gated arm, giving a clean ablation.

Run `python code.py` to build both arms, compare parameter counts, and do a
forward pass from token ids to logits.
"""
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- attention core (steps 1-5) -------------------------------------------
def scaled_dot_product_attention(q, k, v, causal=True):
    d_h = q.shape[-1]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_h)
    if causal:
        n = scores.shape[-1]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


def attention_probs(q, k, causal=True):
    d_h = q.shape[-1]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_h)
    if causal:
        n = scores.shape[-1]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores, dim=-1)


def apply_head_specific_gate(attn_out, x, W_g):
    return attn_out * torch.sigmoid(x @ W_g)


class GatedSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, use_gate=True, bias=False):
        super().__init__()
        assert dim % num_heads == 0
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.use_gate = use_gate
        self.q_proj = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(dim, dim, bias=bias)
        self.v_proj = nn.Linear(dim, dim, bias=bias)
        self.o_proj = nn.Linear(dim, dim, bias=bias)
        if use_gate:
            self.g_proj = nn.Linear(dim, dim, bias=bias)
        self.record_attn = False
        self.last_probs = None

    def _split_heads(self, t):
        B, N, D = t.shape
        return t.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x):
        B, N, D = x.shape
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))
        if self.record_attn:
            self.last_probs = attention_probs(q, k, causal=True).detach()
        attn = scaled_dot_product_attention(q, k, v, causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, N, D)
        if self.use_gate:
            attn = apply_head_specific_gate(attn, x, self.g_proj.weight.t())
        return self.o_proj(attn)


# ---- the assembled model ---------------------------------------------------
@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 64
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    mlp_ratio: int = 4
    dropout: float = 0.0
    use_gate: bool = False


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = cfg.mlp_ratio * cfg.n_embd
        self.fc = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.proj = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = GatedSelfAttention(cfg.n_embd, cfg.n_head, use_gate=cfg.use_gate)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GatedGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos)[None, :, :])
        for blk in self.blocks: x = blk(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
    @torch.no_grad()
    def set_record_attn(self, flag):
        for blk in self.blocks: blk.attn.record_attn = flag
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    torch.manual_seed(0)
    base = GatedGPT(GPTConfig(use_gate=False))
    gate = GatedGPT(GPTConfig(use_gate=True))
    print(f"params base={base.num_params():,}  gated={gate.num_params():,}")
    idx = torch.randint(0, 65, (2, 16))
    logits, loss = gate(idx, idx)
    print("logits", tuple(logits.shape), "loss", float(loss.detach()))
