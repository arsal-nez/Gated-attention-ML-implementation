# Theory — Gated Attention Block

This step assembles Steps 1–3 into a real sub-layer: the multi-head gated self-attention that drops
into a Transformer block. The gate (Step 3) is wired in at position G1, and a single `use_gate`
switch makes the module collapse to the exact baseline — the clean ablation the whole study rests
on.

## What It Is

A self-attention sub-layer turns a sequence `x : (B, N, D)` into a same-shaped sequence by:
projecting `x` into queries, keys, and values; routing information between tokens with causal SDPA,
independently in `H` heads; recombining the heads; optionally gating; and projecting back to `D`
with `W_o`. "Self" because Q, K, V all come from the same `x`; "multi-head" because the `D`
dimensions are split into `H` parallel attention computations.

## Key Equations and Shapes

With `x : (B, N, D)`, `H` heads, `d_h = D/H`:

1. **Project.** $Q = xW_q,\ K = xW_k,\ V = xW_v$, each `(B, N, D)`.
2. **Split heads.** reshape to `(B, N, H, d_h)`, transpose to `(B, H, N, d_h)`.
3. **Attend.** $A_h = \operatorname{SDPA}(Q_h, K_h, V_h)$ per head → `(B, H, N, d_h)`.
4. **Merge.** transpose back and `view` to `(B, N, D)` — call it $Y$.
5. **Gate (G1).** $Y' = Y \odot \sigma(x W_g)$ (skipped if `use_gate=False`).
6. **Project out.** $\text{out} = Y' W_o$, shape `(B, N, D)`.

## Head Splitting and Merging

Splitting is bookkeeping, not computation: `(B, N, D) → (B, N, H, d_h) → (B, H, N, d_h)` places the
head axis next to the batch so SDPA treats each head as an independent problem. Merging is the exact
inverse: `(B, H, N, d_h) → (B, N, H, d_h) → (B, N, D)`. The `.contiguous()` before the final `view`
matters — `transpose` returns a non-contiguous view, and `view` needs contiguous memory. The round
trip must be an exact inverse, or heads get scrambled and the merged layout (which the gate relies
on, Step 3) is wrong.

## Why `use_gate=False` Must Reproduce the Exact Baseline

Every claim in the paper is a *difference* between two models that are identical except for the
gate. If the baseline arm differed in any other way — an extra parameter, a different code path, a
stray scale — the comparison would be confounded and the measured gains meaningless. So the module
builds `g_proj` only when `use_gate=True` and, when it is off, runs plain `Y W_o` with no gate
multiply at all. The baseline is then *literally* standard multi-head attention, and the only moving
part is the gate.

## The Cost of the Gate

The gate adds exactly one projection `W_g` of shape `(D, D)`, i.e. $D^2$ parameters per attention
layer (no bias). Relative to the four existing `(D, D)` projections (`W_q, W_k, W_v, W_o`) that is a
25% increase in the attention sub-layer's projection parameters, and a much smaller fraction of a
full block once the MLP is counted. For the tiny default here ($D = 128$) that is 16,384 extra
parameters per layer — negligible, which is part of the paper's point: a large, consistent benefit
for a tiny, cheap change.

## Paper Context

The paper's change lives in the attention class's forward pass — exactly the `Y ⊙ σ(xW_g)` insert
wired in here via a single toggle.

## Numerical Example

Take the functional form with `x = [[1,0,-1,2],[0,1,1,0]]`, all projections `I₄`, `W_g = 0` (gate
`= σ(0) = 0.5` everywhere), `H = 2` (so `d_h = 2`). Token 0 is the first position, so it attends
only to itself: its merged output is `x[0] = [1,0,-1,2]`, and the 0.5 gate gives `[0.5,0,-0.5,1]`.
Token 1 attends to tokens 0 and 1 within each head, producing
`[0.3302, 0.6698 | ...]`-style mixtures that, after the 0.5 gate, give
`[0.1651, 0.3349, 0.3044, 0.1956]`. Both rows match Step 4 Example 1. (With `W_g = 0` the gate is a
flat 0.5, which is why every coordinate is exactly halved — a real `W_g` would gate each coordinate
differently.)

## Pitfalls

- **Not making the gate toggleable.** If `use_gate=False` still allocates or applies a gate, the
  baseline is not a true baseline and the ablation is confounded.
- **Transposing heads wrong.** Forgetting `.contiguous()` before `view`, or mismatching the split
  and merge transposes, scrambles the heads silently — shapes still look right, numbers are wrong.
- **Gating the wrong tensor.** The gate multiplies the merged attention output `Y` (before `W_o`),
  not Q/K/V and not the projected output. Gating Q/K/V is G2–G4; gating after `W_o` is G5.
