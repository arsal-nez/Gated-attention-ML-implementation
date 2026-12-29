# Notes — The Sigmoid Gate

**Takeaway.** A gate is a learned, **input-dependent** multiplier in $(0,1)$ — one independent
"valve" per coordinate, computed from the current token.

**Equation.**
$$g = \sigma(x W_g), \quad \sigma(z) = \tfrac{1}{1+e^{-z}} \in (0,1)$$

**Shapes.**
- `x`: `(B, N, D)`, `W_g`: `(D, D)` → `g`: `(B, N, D)`.
- Elementwise sigmoid; no bias; no normalization across `D`.

**Why sigmoid.** Bounded in $(0,1)$ (attenuate, never amplify), smooth/differentiable, monotonic
with $\sigma(0)=0.5$.

**Top 3 pitfalls.**
1. Using softmax instead of sigmoid (couples coordinates, caps mass at 1).
2. Adding a bias the spec forbids.
3. Wrong matmul orientation (`x @ W_g`, not `W_g @ x` or a transpose).

**Why it matters next.** Because $g$ depends on $x$, a token can *choose* to close the gate — the
Step 3 ingredient that removes the attention sink.
