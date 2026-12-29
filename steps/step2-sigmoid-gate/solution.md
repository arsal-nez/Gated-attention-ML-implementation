# Solution — The Sigmoid Gate

```python
import torch


def gate_scores(x, W_g):
    """x:(B,N,D), W_g:(D,D) -> g:(B,N,D) in (0,1). g = sigmoid(x @ W_g)."""
    return torch.sigmoid(x @ W_g)
```

### Line by line

- `x @ W_g` — a batched matmul contracting `x`'s last dimension (`D`) with `W_g`'s first dimension.
  For `x` of shape `(B, N, D)` and `W_g` of shape `(D, D)`, the result is `(B, N, D)`: one
  pre-activation per coordinate per token. There is deliberately no bias.
- `torch.sigmoid(...)` — the elementwise logistic $\sigma(z) = 1/(1+e^{-z})$, mapping every entry
  into the open interval $(0, 1)$ independently. No coupling across coordinates, no normalization.
- The result is returned directly. Matmul and `sigmoid` both allocate new tensors and read their
  inputs only, so `x` and `W_g` are never modified, and the output keeps `x`'s dtype.

This one line is the entire gate. Its power is not in its arithmetic but in *where* it is applied
(Step 3) and that `W_g` is learned, making the opening depend on the token.
