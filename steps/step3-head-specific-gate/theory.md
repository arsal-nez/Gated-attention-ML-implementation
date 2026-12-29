# Theory — Head-Specific Gate on the SDPA Output (G1)

This is the heart of Gated Attention (Qiu et al., 2025). Take the sigmoid gate from Step 2 and
multiply it, elementwise, into the attention output **after SDPA but before the output projection**.
That one placement — called **G1** — is what the paper found beats every other gating choice.

## What It Is

Standard attention does $O = W_o \cdot \operatorname{SDPA}(Q,K,V)$. Gated Attention inserts a valve
in between:

$$
Y = \operatorname{SDPA}(Q,K,V)\ \text{(heads merged)}, \qquad
Y' = Y \odot \sigma(x W_g), \qquad
\text{out} = Y' W_o .
$$

The gate is computed from $x$ (the current token's input to the attention layer) and reshaped by
nothing — it is just an elementwise multiply against the `D`-wide attention output.

## The Gating Design Space — and Why G1 Wins

The paper swept *where* to put the gate:

| Position | Where the gate multiplies |
|----------|---------------------------|
| G4 | after Q |
| G3 | after K |
| G2 | after V |
| **G1** | **after the SDPA output** (winner) |
| G5 | after the output projection $W_o$ |

G2–G4 gate the *inputs* to the softmax routing; their effect is largely absorbed by the
projections and the softmax that follow, so they add little. G5 gates *after* $W_o$, so it cannot
change the rank structure of the value→output map — it only rescales an already-formed output. **G1
is the unique position that sits on the value→output path, between the (linear) value mixture and
the (linear) output projection.** That location is what gives it both of its powers below.

## Head-Specific, For Free

$W_g$ is a single $D \times D$ matrix, yet the gate is **head-specific**. Here is why. The merged
attention output $Y$ lays the `H` heads out as contiguous blocks of columns: head $h$ owns
coordinates $[h\cdot d_h,\ (h{+}1)\cdot d_h)$. The gate vector $g = \sigma(x W_g)$ is also `D`-wide
and multiplies $Y$ coordinate-by-coordinate, so the slice of $g$ that lands on head $h$'s block is
*that head's own gate*. One shared linear layer therefore produces `H` independent per-head gates —
no per-head parameters or loops required.

## Elementwise vs Headwise

- **Elementwise (the default/best):** each of the `D` coordinates gets its own gate value. Maximum
  selectivity — the gate can dim some channels of a head while passing others.
- **Headwise:** one scalar per head (shape effectively `H`), broadcast across that head's `d_h`
  coordinates. Simpler and cheaper, and it already removes much of the sink, but it is less
  selective. The paper reports elementwise increases sparsity/selectivity further.

Both are "head-specific"; they differ only in granularity *within* a head.

## Non-Linearity in the V→O Map

Recall from Step 1 that $Y = AV$ is linear in $V$, and $W_o$ is linear, so standard attention's
value→output path is a composition of linear maps — effectively a single low-rank linear
transformation. Inserting $Y' = Y \odot \sigma(x W_g)$ puts an **input-dependent non-linearity**
right in the middle of that path. The multiply is not a fixed reweighting; the factor
$\sigma(x W_g)$ changes with the token, so $\text{out} = (Y \odot g)\,W_o$ is no longer a linear
function of the attention output. This raises the expressiveness of a part of the network that was
previously a rank-limited linear map, at the cost of one extra $D\times D$ projection.

## Query-Dependent Sparsity and the Attention Sink

The gate scores turn out **sparse and query-dependent**: for most tokens many coordinates sit near
0. That changes the economics of attention. In a standard causal model a token that has "nothing to
attend to" still must produce a softmax distribution that sums to 1, so it dumps its mass onto a
convenient no-op position — almost always **token 0** — creating the *attention sink* and the
*massive activations* that come with it. With G1, a token can instead **close the gate** and
suppress its own attention output directly, so it no longer needs to park attention on token 0. The
sink shrinks, the massive activations fall, and long-context extrapolation improves — the same
mechanism Step 5 measures.

## Paper Context

The paper's headline is that a gate "after SDPA" removes the sink while adding non-linearity and
sparsity — exactly G1.

## Numerical Example

`attn_out = [[2,4],[-1,1]]`, `x = [[0,0],[1,-1]]`, `W_g = I`:

- Token 0: gate $= \sigma([0,0]) = [0.5, 0.5]$, so $Y' = [2\cdot0.5,\ 4\cdot0.5] = [1, 2]$.
- Token 1: gate $= \sigma([1,-1]) = [0.7311, 0.2689]$, so
  $Y' = [-1\cdot0.7311,\ 1\cdot0.2689] = [-0.7311, 0.2689]$.

Result `[[1, 2], [-0.7311, 0.2689]]`, matching Step 3 Example 1. Token 0, with a neutral input,
passes through at half strength; token 1 dims its first coordinate and strongly suppresses the
second.

## Pitfalls

- **Broadcasting mistakes.** `attn_out` and `g` are both `(B, N, D)`; multiply them directly. If you
  reshape or unsqueeze to "broadcast across heads", you have misunderstood — head-specificity is
  already baked into the contiguous column layout.
- **Gating after `W_o` (that is G5).** Applying the gate to the projected output cannot add
  non-linearity to the value→output map; it only rescales the result. G1 gates *before* `W_o`.
- **Confusing headwise and elementwise.** Headwise is one scalar per head; elementwise is one value
  per coordinate. This step (and the paper's default) is **elementwise**.
