# Solution — The Attention-Sink Metric

```python
import math
import torch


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
```

### Line by line

- `attention_probs` is Step 1 with the final `@ v` removed. It computes scaled scores
  `q @ k.transpose(-2, -1) / sqrt(d_h)`, masks the strict upper triangle with `float("-inf")`, and
  returns `softmax(scores, dim=-1)` — the `(B, H, N, N)` weight matrix whose rows each sum to 1.
  Keeping this as a separate function (rather than reading weights out of SDPA) is deliberate: it is
  the *manual* attention path, so the probabilities are actually available to inspect.
- `probs[..., 0]` selects the **key-0 column** for every batch, head, and query — shape
  `(B, H, N)`. The `...` keeps all leading axes; the trailing `0` indexes the last (key) axis. This
  is the mass each query sent to token 0.
- `.mean()` averages that over everything left — batch, head, and query — producing a single scalar.
  A high value means attention is concentrating on token 0: a strong sink.

The metric is intentionally one number per layer, so Step 6 can plot sink-vs-layer for the baseline
and gated models and read the difference at a glance. Inputs are only read, and tensors keep `q`'s
dtype.
