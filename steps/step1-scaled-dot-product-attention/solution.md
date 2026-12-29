# Solution — Scaled Dot-Product Attention

```python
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
```

### Line by line

- `d_h = q.shape[-1]` — the per-head dimension, the thing we scale by. Reading it from the tensor
  keeps the function shape-agnostic.
- `scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_h)` — `@` is a batched matmul over the last two
  dims, so this computes an `(B, H, N, N)` score matrix for every batch and head at once.
  `k.transpose(-2, -1)` turns `(B,H,N,d_h)` into `(B,H,d_h,N)` so the contraction is over `d_h`.
  Dividing by `math.sqrt(d_h)` is the "scaled" step that keeps the logits unit-variance.
- `mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)` — a boolean matrix that is
  `True` **strictly above** the diagonal (`diagonal=1` excludes the diagonal itself). Those are the
  future positions. It is built on `q.device` so it works on CPU or GPU.
- `scores.masked_fill(mask, float("-inf"))` — set every future score to $-\infty$ so softmax maps
  it to exactly 0. This returns a new tensor; the inputs are never mutated.
- `torch.softmax(scores, dim=-1)` — normalize over the **key** axis; each query row becomes a
  probability distribution.
- `probs @ v` — weighted sum of the value vectors, shape `(B, H, N, d_h)`. Matmul preserves the
  dtype of its inputs, so the result keeps `q`'s dtype.

No tensor passed in is modified: `transpose` returns a view that is only read, and `masked_fill`
(without the trailing underscore) and `softmax` both allocate new tensors.
