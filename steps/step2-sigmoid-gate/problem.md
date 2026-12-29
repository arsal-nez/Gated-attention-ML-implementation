# The Sigmoid Gate

**Step 2 of 6 · Difficulty: Easy**

Implement the **sigmoid gate**. Given an input `x` of shape `(B, N, D)` and a gate projection
matrix `W_g` of shape `(D, D)` (no bias), return the gate scores `g = sigmoid(x @ W_g)` with shape
`(B, N, D)` and the dtype of `x`, with the arithmetic done in that dtype. Do not modify the input
tensors.

## Equation

$$
g = \sigma(x W_g), \qquad \sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)
$$

Here, `x` is `(B, N, D)` — `B` batch, `N` sequence length, `D` model dimension — and `W_g` is the
`(D, D)` gate projection. Every entry of `g` lies strictly in the open interval $(0, 1)$.

## Visualization

A per-coordinate "valve" diagram: each of the `D` output coordinates gets its own value in `(0,1)`,
drawn from the current token — near 0 means *closed* (suppress), near 1 means *open* (pass through).

## Examples

**Example 1.** `x = [[1,-1],[0,2]]`, `W_g = I` (identity), so `x @ W_g = x`:

```
[[[0.7310585786300049, 0.2689414213699951],
  [0.5, 0.8807970779778823]]]
```

Explanation: $\sigma(1)=0.7311$, $\sigma(-1)=0.2689$, $\sigma(0)=0.5$, $\sigma(2)=0.8808$. With the
identity matrix the gate is just the elementwise sigmoid of `x`.

**Example 2.** A coordinate with a large positive pre-activation opens (→ 1); a large negative one
closes (→ 0); zero sits exactly at `0.5`. The gate is smooth and monotonic everywhere.

## Hints

- **Hint 1.** The projection is a plain matmul on the last axis: `x @ W_g`, shape `(B, N, D)`.
- **Hint 2.** Apply `torch.sigmoid` elementwise to the result. No bias term.
- **Hint 3.** Do **not** use softmax — softmax couples the `D` coordinates and forces them to sum to
  1. The gate must treat each coordinate independently.

## Requirements

- Use PyTorch.
- Return a PyTorch tensor with shape `(B, N, D)` that keeps the dtype of `x`, with the arithmetic
  done in that dtype.
- Use `sigmoid`, applied elementwise; no bias.
- Do not modify the input tensors.

## Constraints

- `x` is a tensor with shape `(B, N, D)` and dtype float32 or float64; `W_g` is `(D, D)`.
- Public cases and custom Run inputs are float64.
