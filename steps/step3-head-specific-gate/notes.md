# Notes — Head-Specific Gate on the SDPA Output (G1)

**Takeaway.** Multiply the merged SDPA output by a query-dependent sigmoid gate **before** $W_o$
(position **G1**). This is the entire architectural change of the paper.

**Equation.**
$$Y' = Y \odot \sigma(x W_g), \qquad \text{out} = Y' W_o$$

**Shapes.**
- `attn_out`, `x`: `(B, N, D)`; `W_g`: `(D, D)` → `Y'`: `(B, N, D)`.
- Elementwise multiply; both operands are `(B, N, D)` (no broadcasting).

**Why it works (two reasons).**
1. **Non-linearity** — the gate sits on the otherwise-linear, low-rank value→output path and makes
   it input-dependent and non-linear.
2. **Query-dependent sparsity** — a token can *close the gate* instead of parking attention on
   token 0, which removes the **attention sink** and the massive activations.

**Head-specific for free.** One `D×D` `W_g`; each head owns a contiguous `d_h`-wide column block, so
its slice of the gate is its own gate. Elementwise = per coordinate; headwise = one scalar per head.

**G1 vs the rest.** G2–G4 gate softmax inputs (little effect); G5 gates after $W_o$ (only rescales,
no added rank). G1 is the unique spot on the value→output path.

**Top 3 pitfalls.**
1. Broadcasting/reshaping instead of a direct `(B,N,D) * (B,N,D)` multiply.
2. Gating after `W_o` (that is G5, not G1).
3. Confusing headwise (scalar per head) with elementwise (per coordinate).
