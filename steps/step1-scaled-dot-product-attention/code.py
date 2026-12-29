"""Step 1 — Scaled Dot-Product Attention (self-contained solution).

Run `python code.py` for a tiny demonstration.
"""
import math
import torch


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


if __name__ == "__main__":
    torch.set_printoptions(precision=6, sci_mode=False)
    q = torch.tensor([[[[1., 0.], [0., 1.], [1., 1.]]]], dtype=torch.float64)
    k = q.clone()
    v = torch.tensor([[[[1., 0.], [0., 1.], [2., 2.]]]], dtype=torch.float64)
    print(scaled_dot_product_attention(q, k, v, causal=True))
