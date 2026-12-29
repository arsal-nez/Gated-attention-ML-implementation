# Scaled Dot-Product Attention

**Step 1 of 6 · Difficulty: Easy**

Implement causal **scaled dot-product attention (SDPA)**. Given per-head query, key, and value
tensors `q`, `k`, `v` each of shape `(B, H, N, d_h)`, return the attention output of shape
`(B, H, N, d_h)` and the dtype of `q`, with the arithmetic done in that dtype. Do not modify the
input tensors.

## Equation

$$
A = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_h}} + M\right) V
$$

where $M$ is the causal mask: $M_{ij} = -\infty$ for $j > i$ (a key in the future of the query)
and $0$ otherwise.

Here, `q`, `k`, `v` are `(B, H, N, d_h)`: `B` is batch, `H` is num_heads, `N` is sequence
length, `d_h` is the per-head dimension. The scores $QK^{\top}$ are `(B, H, N, N)`; softmax is
taken over the **last axis** (the key axis).

## Visualization

An `N × N` grid of attention weights per head: the upper triangle (future keys) is blacked out
by the mask, and each row sums to 1 over the remaining lower-triangular entries.

## Examples

**Example 1.** `q = k = [[1,0],[0,1],[1,1]]`, `v = [[1,0],[0,1],[2,2]]` (one batch, one head), causal:

```
[[[[1.0, 0.0],
   [0.33023845067334306, 0.6697615493266569],
   [1.2552347652268308, 1.2552347652268308]]]]
```

Explanation: token 0 can only attend to itself, so its output equals `v[0] = [1, 0]`. Token 2
attends to all three positions and mixes their values, pulling toward `v[2] = [2, 2]`.

**Example 2 (the probabilities behind it).** With the same `q, k`, the row-normalized weights are
`[[1,0,0], [0.3302, 0.6698, 0], [0.2483, 0.2483, 0.5035]]` — every row sums to 1 and the upper
triangle is exactly 0.

## Hints

- **Hint 1.** Compute raw scores with a batched matmul: `q @ k.transpose(-2, -1)`, then divide by
  `sqrt(d_h)`.
- **Hint 2.** Build a boolean mask that is `True` strictly above the diagonal
  (`torch.triu(..., diagonal=1)`) and `masked_fill` those positions with `float("-inf")` before
  the softmax.
- **Hint 3.** Softmax over `dim=-1`, then multiply the probabilities by `v`.

## Requirements

- Use PyTorch.
- Return a PyTorch tensor with shape `(B, H, N, d_h)` that keeps the dtype of `q`, with the
  arithmetic done in that dtype.
- Apply the causal mask so no position attends to a future key.
- Do not modify the input tensors.

## Constraints

- `q`, `k`, `v` are tensors with shape `(B, H, N, d_h)` and dtype float32 or float64.
- Public cases and custom Run inputs are float64.
