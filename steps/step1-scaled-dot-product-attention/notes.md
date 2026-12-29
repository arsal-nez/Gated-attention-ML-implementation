# Notes — Scaled Dot-Product Attention

**Takeaway.** Attention is content-based routing: score every query against every key, softmax over
keys, read out a weighted average of values. Scale by $\sqrt{d_h}$ and mask the future.

**Equation.**
$$A = \operatorname{softmax}\!\left(\tfrac{QK^{\top}}{\sqrt{d_h}} + M\right) V$$

**Shapes.**
- `q, k, v`: `(B, H, N, d_h)` → output `(B, H, N, d_h)`.
- scores / weights: `(B, H, N, N)`, softmax over `dim=-1` (keys).
- mask $M$: $-\infty$ strictly above the diagonal, else $0$.

**Top 3 pitfalls.**
1. Forgetting the causal mask (or applying it after softmax).
2. Dividing by `d_h` instead of `math.sqrt(d_h)`.
3. Softmax over the query axis instead of the key axis (`dim=-1`).

**Why it matters next.** The value→output path here is **linear and low-rank** — exactly what the
gate in Step 3 breaks by inserting a non-linearity between $V$ and $W_o$.
