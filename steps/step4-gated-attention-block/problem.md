# Gated Attention Block

**Step 4 of 6 · Difficulty: Medium**

Implement one full **multi-head gated self-attention sub-layer**. From the input `x` of shape
`(B, N, D)`: project to Q, K, V; split into `H` heads; run causal SDPA per head; merge the heads
back to `(B, N, D)`; apply the G1 head-specific elementwise gate; then apply the output projection.
Setting `use_gate=False` must reproduce the exact baseline (no gate). Return a tensor of shape
`(B, N, D)` and the dtype of `x`, with the arithmetic done in that dtype. Do not modify the input
tensors.

## Equation

$$
Y = \operatorname{merge}\big(\operatorname{SDPA}(Q, K, V)\big), \qquad
\text{out} = \big(Y \odot \sigma(x W_g)\big) W_o
$$

with $Q = x W_q,\ K = x W_k,\ V = x W_v$ (each split into `H` heads of size $d_h = D/H$). With
`use_gate=False`, drop the gate: $\text{out} = Y W_o$.

Here `x` is `(B, N, D)`; `W_q, W_k, W_v, W_o, W_g` are `(D, D)`; `H` is num_heads and `d_h = D/H`.

## Visualization

A pipeline diagram: `x → {Q,K,V} → split H heads → causal SDPA per head → concat → ⊙ gate(x) →
W_o → out`. The gate branch tees off from `x` directly and rejoins just before `W_o`.

## Examples

**Example 1 (functional form, gate neutralized).** `x = [[1,0,-1,2],[0,1,1,0]]`, all of
`W_q=W_k=W_v=W_o = I₄`, `W_g = 0` (so the gate is `σ(0)=0.5` everywhere), `H = 2`:

```
[[[0.5, 0.0, -0.5, 1.0],
  [0.16511922533667153, 0.33488077466332844, 0.3044296825069569, 0.19557031749304313]]]
```

Explanation: token 0 attends only to itself, so its merged output is `x[0] = [1,0,-1,2]`; the gate
halves it → `[0.5, 0, -0.5, 1]`. Token 1 mixes tokens 0 and 1 per head, then is halved by the gate.

**Example 2 (toggle).** The same module with `use_gate=False` skips the `⊙ σ(xW_g)` factor entirely
and returns `Y W_o` — the plain multi-head attention baseline. This single switch is the only
difference between the two arms of every experiment.

## Hints

- **Hint 1.** Split heads by reshaping `(B, N, D) → (B, N, H, d_h)` then transposing to
  `(B, H, N, d_h)`; merge by the exact inverse (`transpose` then `.contiguous().view(B, N, D)`).
- **Hint 2.** Reuse Steps 1 and 3: causal SDPA per head, then `apply_head_specific_gate` on the
  merged `(B, N, D)` output — gate *before* `W_o`.
- **Hint 3.** Make the gate genuinely optional: when `use_gate=False`, build no `g_proj` and never
  multiply by a gate, so the baseline is bit-for-bit plain attention.

## Requirements

- Use PyTorch.
- Return a PyTorch tensor with shape `(B, N, D)` that keeps the dtype of `x`, with the arithmetic
  done in that dtype.
- Split/merge heads correctly and apply the gate (position G1) before the output projection.
- `use_gate=False` must reproduce the exact ungated baseline.
- Do not modify the input tensors.

## Constraints

- `x` is a tensor with shape `(B, N, D)` and dtype float32 or float64; all projections are `(D, D)`;
  `D` is divisible by `H`.
- Public cases and custom Run inputs are float64.
