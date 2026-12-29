"""Step 4 — Gated Attention Block (self-contained solution).

Provides both the `GatedSelfAttention` nn.Module and a pure-functional form
`gated_attn_fn` used for grading. `use_gate=False` recovers the baseline exactly.

Run `python code.py` for a tiny demonstration.
"""
import math
import torch
import torch.nn as nn


def scaled_dot_product_attention(q, k, v, causal=True):
    d_h = q.shape[-1]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_h)
    if causal:
        n = scores.shape[-1]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return probs @ v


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
    """y = (gate(x) * SDPA(Q,K,V)) W_o. use_gate=False recovers the baseline."""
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


def gated_attn_fn(x, Wq, Wk, Wv, Wo, Wg, num_heads):
    """Pure-functional gated attention for grading. Weights are (D, D) matrices
    applied on the right (x @ W). Passing Wg = 0 disables the gate's effect only
    partially (sigmoid(0)=0.5); use the reference weights from the tests."""
    B, N, D = x.shape
    dh = D // num_heads
    heads = lambda t: (x @ t).view(B, N, num_heads, dh).transpose(1, 2)
    a = scaled_dot_product_attention(heads(Wq), heads(Wk), heads(Wv), True)
    a = a.transpose(1, 2).contiguous().view(B, N, D) * torch.sigmoid(x @ Wg)
    return a @ Wo


if __name__ == "__main__":
    torch.set_printoptions(precision=6, sci_mode=False)
    x = torch.tensor([[[1., 0., -1., 2.], [0., 1., 1., 0.]]], dtype=torch.float64)
    I4 = torch.eye(4, dtype=torch.float64)
    print(gated_attn_fn(x, I4, I4, I4, I4, torch.zeros(4, 4, dtype=torch.float64), num_heads=2))
