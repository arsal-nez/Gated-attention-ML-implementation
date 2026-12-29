# Theory — Scaled Dot-Product Attention

Scaled dot-product attention is the core mixing operation of a Transformer. Each token builds a
**query**, compares it against every token's **key** to get a similarity score, turns those
scores into a probability distribution with softmax, and reads out a weighted average of the
**values**. The "scaled" part — dividing by $\sqrt{d_h}$ — is what keeps that softmax well-behaved.
This is the baseline that Gated Attention (Qiu et al., 2025) modifies downstream.

## What It Is

Attention answers one question for every token: *"given what I am looking for (my query), how much
should I listen to each other token, and what do I take from them?"* It is content-based routing.
Nothing is learned inside SDPA itself — the learnable parameters live in the projections that
produce `q`, `k`, `v` (Step 4). SDPA is the fixed arithmetic in the middle.

## Key Equations

Let `q, k, v` be `(B, H, N, d_h)`.

1. **Scores.** $S = \dfrac{QK^{\top}}{\sqrt{d_h}}$, shape `(B, H, N, N)`. Entry $S_{ij}$ is how much
   query $i$ matches key $j$.
2. **Mask.** $S \leftarrow S + M$ with $M_{ij} = -\infty$ for $j>i$. After softmax those entries
   become exactly 0.
3. **Weights.** $A = \operatorname{softmax}(S)$ over the key axis (`dim=-1`); each row sums to 1.
4. **Output.** $O = A V$, shape `(B, H, N, d_h)`.

## Why Scale by $\sqrt{d_h}$

If the entries of $q$ and $k$ are roughly independent with unit variance, then each dot product
$q_i \cdot k_j = \sum_{m=1}^{d_h} q_{im} k_{jm}$ is a sum of $d_h$ unit-variance terms, so its
variance is about $d_h$ and its standard deviation about $\sqrt{d_h}$. Large logits push softmax
into a near one-hot, saturated regime where gradients vanish. Dividing by $\sqrt{d_h}$ rescales the
logits back to unit variance, so softmax stays in its sensitive, trainable range. Scaling by
$d_h$ (not its square root) would *over*-shrink the logits and wash out real differences.

## The Causal Mask

A decoder language model predicts token $t+1$ from tokens $1\dots t$. If position $t$ could attend
to position $t+5$, the model would peek at the answer during training and collapse to a trivial
copy. The mask zeroes every "future" weight so position $i$ mixes only positions $\le i$. Because
we add $-\infty$ *before* softmax, the forbidden weights are exactly 0 and contribute nothing to
either the output or the normalizer.

## Permutation Structure and the Linear V→O Map

Two properties matter later. First, attention is **permutation-equivariant** in the token axis up
to the mask and positional information — it has no built-in notion of order, which is why models add
positional embeddings. Second, and crucially for Gated Attention: **the map from values to output
is linear.** $O = A V$ is a (data-dependent but, for fixed $A$, linear) combination of value
vectors, and the subsequent output projection $W_o$ is linear too. Stacking linear maps keeps the
value→output path low-rank and linear. Step 3 inserts a non-linearity exactly here.

## Paper Context

The authors describe the standard value→output path as a "low-rank" linear map and insert a gate to
make it expressive — motivating everything in Steps 2–3.

## Numerical Example

Take one head, $d_h = 2$, `q = k = [[1,0],[0,1],[1,1]]`. Raw scores $QK^{\top}$:

```
[[1, 0, 1],
 [0, 1, 1],
 [1, 1, 2]]
```

Divide by $\sqrt{2} \approx 1.4142$, mask the strict upper triangle to $-\infty$, softmax each row:

```
row 0: [1, 0, 0]                                 (only key 0 is visible)
row 1: [0.3302, 0.6698, 0]
row 2: [0.2483, 0.2483, 0.5035]
```

With `v = [[1,0],[0,1],[2,2]]`, the output rows are `v[0]`, `0.3302·v[0]+0.6698·v[1]`, and the full
mix — giving `[[1,0],[0.3302,0.6698],[1.2552,1.2552]]`, matching Step 1 Example 1.

## Pitfalls

- **Forgetting the mask.** Without it a decoder sees the future and training loss looks great while
  generation is garbage. The mask must be applied *before* softmax.
- **Scaling by `d_h` instead of `sqrt(d_h)`.** A common typo; it under-scales the logits and hurts
  learning. Always `/ math.sqrt(d_h)`.
- **Softmax over the wrong axis.** It must be the **key** axis (`dim=-1`) so each query's weights
  sum to 1. Softmax over the query axis is a silent, wrong bug.
- **Dtype drift.** Do the arithmetic in the input dtype; don't silently upcast to float32 when the
  input is float64, or your outputs won't match a float64 reference.
