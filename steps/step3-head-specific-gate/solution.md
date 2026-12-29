# Solution — Head-Specific Gate on the SDPA Output (G1)

```python
import torch


def gate_scores(x, W_g):
    """x:(B,N,D), W_g:(D,D) -> g:(B,N,D) in (0,1). g = sigmoid(x @ W_g)."""
    return torch.sigmoid(x @ W_g)


def apply_head_specific_gate(attn_out, x, W_g):
    """attn_out:(B,N,D) merged SDPA output; x:(B,N,D); W_g:(D,D).
    Returns attn_out * sigmoid(x @ W_g), elementwise and head-specific."""
    return attn_out * gate_scores(x, W_g)
```

### Line by line

- `gate_scores(x, W_g)` — the Step 2 gate, reused verbatim. It returns a `(B, N, D)` tensor in
  $(0,1)$ computed from the current token's input `x`, not from `attn_out`. Computing the gate from
  `x` is what makes it **query-dependent**.
- `attn_out * gate_scores(x, W_g)` — a plain elementwise multiply of two `(B, N, D)` tensors. No
  broadcasting, no reshaping: the gate lines up coordinate-for-coordinate with the merged attention
  output, and because each head occupies a contiguous block of those coordinates, the multiply is
  automatically **head-specific and elementwise**.
- The gate is applied to `attn_out` (position **G1** — before any output projection). In the full
  block (Step 4) `W_o` is applied *after* this function returns.
- Inputs are read-only: `gate_scores` allocates a new tensor and `*` allocates the product, so
  `attn_out`, `x`, and `W_g` are never modified, and the result keeps `attn_out`'s dtype.

The whole paper's architectural change is this one multiply. Everything else — stability, longer
context, no attention sink — follows from *where* it sits and that `W_g` is learned.
