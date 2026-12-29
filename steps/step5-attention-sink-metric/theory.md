# Theory — The Attention-Sink Metric

To *show* that Gated Attention removes the attention sink, you first need to *measure* the sink.
This step builds a one-number probe: the mean attention mass that lands on key position 0. It is the
instrument behind Step 6's hero figure.

## What It Is — the Attention Sink

In trained causal language models, a large share of attention across layers piles onto the **first
token**, regardless of its content. The first token becomes a *sink*: a convenient "parking spot"
for attention mass that a token does not actually want to spend. It is a widely observed artifact
(the basis of "attention sink" / "StreamingLLM" findings) and it travels with **massive
activations** — a few residual-stream coordinates growing to huge magnitudes.

## Key Equations and Shapes

`attention_probs` is Step 1 stopped one step early — it returns the weights, not the output:

1. $S = QK^{\top}/\sqrt{d_h}$, mask the strict upper triangle to $-\infty$.
2. $A = \operatorname{softmax}(S)$ over the key axis → `(B, H, N, N)`, each query row summing to 1.

The sink score reads one column of $A$:

$$
\text{sink}(A) = \operatorname{mean}_{b,h,i}\ A_{b,h,i,0}
$$

— the key-0 column (`probs[..., 0]`, shape `(B, H, N)`), averaged over batch, head, and query.

## Why Causal LMs Form a Sink

Softmax is a *forced* probability distribution: every query's weights must sum to 1, even a query
that would prefer to attend to nothing. The model cannot output "attend to no one." So it learns a
release valve — route the unwanted mass to a fixed, harmless position. Token 0 is ideal: it is
visible to *every* query under the causal mask (it is in everyone's past), and it is the same
target for all of them, so the network can carve out a dedicated no-op there. Early tokens like
token 0 are also themselves forced to attend almost entirely to position 0 (token 0 can only see
itself), which inflates the column further.

## Why It Correlates With Massive Activations

Parking large, constant attention mass on token 0 pumps a large, roughly constant vector into the
residual stream at those positions every layer. To keep that fixed contribution from corrupting
real computation, the network pushes it into a few dedicated coordinates and lets them grow very
large — the "massive activations." Sink and massive activations are two views of the same no-op
mechanism, which is why suppressing one suppresses the other.

## How Gating Removes It

The G1 gate (Step 3) gives the model the escape hatch softmax denies it. A token that wants to
attend to nothing no longer has to route mass to token 0 — it can **close the output gate** and zero
out its own attention contribution directly. With that option available, the learned incentive to
build a token-0 sink disappears: the sink score falls (especially in deeper layers), and the massive
activations fall with it. That is exactly the gap Step 6 plots between the baseline and gated arms.

## Paper Context

The paper reports that head-specific gating reduces the sink and that elementwise gating increases
sparsity/selectivity further — a direct, measurable consequence of the design.

## Numerical Example

`q = k = [[1,0],[0,1],[1,1]]`, causal. The probability matrix is

```
[[1.0,     0.0,     0.0    ],
 [0.33024, 0.66976, 0.0    ],
 [0.24826, 0.24826, 0.50349]]
```

The key-0 column is `[1.0, 0.33024, 0.24826]`; its mean is
$(1.0 + 0.33024 + 0.24826)/3 = 0.52616$, matching Step 5 Example 2. Even in this tiny untrained
example, key 0 carries the most mass — the structural pull a trained model amplifies into a sink.

## Pitfalls

- **Measuring the query axis instead of the key axis.** The sink is a *key* position; it is the last
  axis of `probs`. Use `probs[..., 0]` (key 0), not `probs[:, :, 0, :]` (query 0).
- **Mishandling masked entries.** Masked future positions are $-\infty$ before softmax and exactly 0
  after; they are already excluded from the key-0 column, which is a *past* position for every
  query, so no special casing is needed — but don't add $0$s from the query axis by averaging the
  wrong slice.
- **Averaging over the wrong dims.** The score averages over batch, head, and query (everything left
  after selecting key 0). A plain `.mean()` of `probs[..., 0]` is correct; summing instead of
  meaning, or averaging before selecting the column, gives the wrong number.
