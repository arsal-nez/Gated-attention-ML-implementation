# Head-Specific Gate on the SDPA Output (G1)

**Step 3 of 6 · Difficulty: Medium**

Implement the **G1 gate**: apply a head-specific, elementwise sigmoid gate to the merged attention
output. Given the merged SDPA output `attn_out` of shape `(B, N, D)`, the attention input `x` of
shape `(B, N, D)`, and the gate projection `W_g` of shape `(D, D)`, return
`attn_out * sigmoid(x @ W_g)` with shape `(B, N, D)` and the dtype of `attn_out`, with the
arithmetic done in that dtype. Do not modify the input tensors.

## Equation

$$
Y' = Y \odot \sigma(x W_g)
$$

where $Y$ is `attn_out` (the SDPA output with all heads concatenated), $\odot$ is the elementwise
(Hadamard) product, and $\sigma(x W_g)$ is the Step 2 gate. This is **position G1** — the gate sits
*after* SDPA and *before* the output projection $W_o$.

Here `attn_out`, `x` are `(B, N, D)` and `W_g` is `(D, D)`. Because $W_g$ maps $D \to D$ and each
head owns a contiguous block of those `D` columns, one shared linear layer produces an independent
gate per head — **head-specific for free**.

## Visualization

The `D`-wide attention output row for a token, drawn as `H` contiguous head-blocks, each block
multiplied coordinate-by-coordinate by its slice of the gate vector — some coordinates dimmed toward
0, others passed through near 1.

## Examples

**Example 1.** `attn_out = [[2,4],[-1,1]]`, `x = [[0,0],[1,-1]]`, `W_g = I`:

```
[[[1.0, 2.0],
  [-0.7310585786300049, 0.2689414213699951]]]
```

Explanation: token 0 has `x = [0,0]`, so the gate is `σ(0) = 0.5` on both coordinates →
`[2·0.5, 4·0.5] = [1, 2]`. Token 1 has `x = [1,-1]` → gate `[σ(1), σ(-1)] = [0.7311, 0.2689]` →
`[-1·0.7311, 1·0.2689] = [-0.7311, 0.2689]`.

**Example 2.** If `x` makes the gate ≈ 1 everywhere (large positive pre-activations), `Y' ≈ Y` and
the gate is a no-op; if the gate ≈ 0, the token's attention contribution is suppressed before it
ever reaches $W_o$.

## Hints

- **Hint 1.** Reuse Step 2: compute `g = sigmoid(x @ W_g)`, shape `(B, N, D)`.
- **Hint 2.** Multiply elementwise: `attn_out * g`. Broadcasting is *not* needed — both are
  `(B, N, D)`; if you find yourself unsqueezing, something is off.
- **Hint 3.** Do not touch the output projection here. The gate is applied to `Y`, **before** `W_o`.
  Gating *after* `W_o` would be a different design (G5).

## Requirements

- Use PyTorch.
- Return a PyTorch tensor with shape `(B, N, D)` that keeps the dtype of `attn_out`, with the
  arithmetic done in that dtype.
- Apply the gate elementwise to the merged (all-heads) attention output.
- Do not modify the input tensors.

## Constraints

- `attn_out`, `x` are tensors with shape `(B, N, D)` and dtype float32 or float64; `W_g` is `(D, D)`.
- Public cases and custom Run inputs are float64.
