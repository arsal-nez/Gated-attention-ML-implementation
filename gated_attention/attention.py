import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# Step 1: Scaled Dot-Product Attention (the baseline)
def scaled_dot_product_attention(q, k, v, causal=True):
    """Causal scaled dot-product attention.
    q, k, v : (B, H, N, d_h). Returns (B, H, N, d_h) in the dtype of q.
    A = softmax(Q Kᵀ / sqrt(d_h) + mask) V."""
    d_h = q.shape[-1]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_h)
    if causal:
        n = scores.shape[-1]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return probs @ v


# Step 2: The sigmoid gate  g = sigmoid(x W_g)
def gate_scores(x, W_g):
    """x:(B,N,D), W_g:(D,D) -> g:(B,N,D) in (0,1). g = sigmoid(x @ W_g)."""
    return torch.sigmoid(x @ W_g)


# Step 3: Head-specific gate on the SDPA output (position G1)
def apply_head_specific_gate(attn_out, x, W_g):
    """attn_out:(B,N,D) merged SDPA output; x:(B,N,D); W_g:(D,D).
    Returns attn_out * sigmoid(x @ W_g), elementwise and head-specific."""
    return attn_out * gate_scores(x, W_g)


# Step 4: One full multi-head gated self-attention sub-layer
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


# Step 5: The attention-sink measurement
def attention_probs(q, k, causal=True):
    d_h = q.shape[-1]
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_h)
    if causal:
        n = scores.shape[-1]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores, dim=-1)


def sink_score(probs):
    """probs:(B,H,N,N) -> scalar: mean attention mass on key position 0."""
    return probs[..., 0].mean()
