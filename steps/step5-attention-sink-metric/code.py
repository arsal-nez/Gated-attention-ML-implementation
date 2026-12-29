"""Step 5 — The Attention-Sink Metric (self-contained solution).

Run `python code.py` for a tiny demonstration.
"""
import math
import torch


def attention_probs(q, k, causal=True):
    """q, k : (B, H, N, d_h). Returns the attention probability matrix
    (B, H, N, N) = softmax(Q Kᵀ / sqrt(d_h) + mask) along the key axis."""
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


if __name__ == "__main__":
    torch.set_printoptions(precision=6, sci_mode=False)
    q = torch.tensor([[[[1., 0.], [0., 1.], [1., 1.]]]], dtype=torch.float64)
    k = q.clone()
    probs = attention_probs(q, k, causal=True)
    print(probs)
    print("sink score:", float(sink_score(probs)))
