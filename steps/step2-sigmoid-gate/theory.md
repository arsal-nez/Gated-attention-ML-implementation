# Theory — The Sigmoid Gate

A **gate** is a learned, input-dependent multiplier in $(0, 1)$ that decides, per coordinate, how
much signal to let through. In Gated Attention (Qiu et al., 2025) the gate is computed from the
current token's representation and is applied to the attention output; this step builds the gate
itself in isolation.

## What It Is

Think of a row of valves, one per output coordinate. Each valve's opening is set by the current
token: $g = \sigma(x W_g)$. A value near 1 passes the coordinate through almost unchanged; a value
near 0 shuts it off. Because $\sigma$ is smooth and monotonic, the network can learn any opening
and move it continuously during training — there are no hard, non-differentiable switches.

## Key Equations

For one token vector $x \in \mathbb{R}^D$:

1. **Pre-activation.** $z = x W_g \in \mathbb{R}^D$ (a linear projection, no bias).
2. **Gate.** $g = \sigma(z)$, elementwise, $g \in (0,1)^D$.

Batched, with `x : (B, N, D)` and `W_g : (D, D)`, the result `g` is `(B, N, D)` — one independent
gate value for every coordinate of every token.

## Why Sigmoid

Three properties make sigmoid the right valve:

- **Bounded in $(0,1)$.** It is a genuine "fraction of signal to keep", so it can attenuate but
  never blow up a coordinate (a multiplier $>1$ could destabilize training).
- **Smooth and differentiable.** $\sigma'(z) = \sigma(z)(1-\sigma(z))$ is defined everywhere, so the
  gate trains with ordinary backprop.
- **Monotonic with a clean zero point.** $\sigma(0) = 0.5$, large positive $z \to 1$ (open), large
  negative $z \to 0$ (closed). The model steers a coordinate open or closed just by moving its
  pre-activation.

## Query-Dependence vs a Static Scale

The key word is **input-dependent**. $g$ is recomputed from $x$ for every token, so the same model
can open a coordinate for one token and close it for the next. Contrast this with a static learned
scale — a fixed parameter vector $s$ multiplied in as $x \cdot s$. A static scale can only learn one
global opening per coordinate; it cannot react to content. Query-dependence is what later lets a
token *choose* to suppress its attention output (Step 3) instead of being forced to route attention
somewhere — the mechanism behind attention-sink removal.

## Why Not Softmax

Softmax over the `D` coordinates would force $\sum_d g_d = 1$, coupling the coordinates: opening one
necessarily closes others, and no coordinate can exceed 1. That is a competition, not a set of
independent valves. The gate needs each coordinate free to open or close on its own, so it uses an
elementwise sigmoid.

## Paper Context

The paper frames this as an input-dependent, sparse gate — the gate scores end up sparse and
selective, which is what drives the sparsity and sink-free results later.

## Numerical Example

`x = [[1,-1],[0,2]]`, `W_g = I`, so $z = x$. Apply sigmoid elementwise:

```
σ(1)  = 0.7310585786300049
σ(-1) = 0.2689414213699951
σ(0)  = 0.5
σ(2)  = 0.8807970779778823
```

giving `[[0.7311, 0.2689], [0.5, 0.8808]]`, matching Step 2 Example 1. Note $\sigma(1)+\sigma(-1)=1$
— a reflection symmetry of sigmoid, not a normalization constraint.

## Pitfalls

- **Using softmax instead of sigmoid.** This couples the coordinates and caps the whole vector's
  mass at 1. The gate must be an independent per-coordinate sigmoid.
- **Adding a bias when the spec says none.** $W_g$ has no bias here; an extra bias shifts every gate
  and will not match the reference.
- **Wrong matmul orientation.** It is `x @ W_g` (contract `x`'s last dim with `W_g`'s first), giving
  `(B, N, D)`. Transposing `W_g` silently changes the gate.
