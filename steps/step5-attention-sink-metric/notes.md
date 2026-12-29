# Notes — The Attention-Sink Metric

**Takeaway.** The attention sink is attention mass piling onto **token 0** as a no-op parking spot.
Measure it as the mean of the key-0 column of the attention weights.

**Equation.**
$$A = \operatorname{softmax}\!\left(\tfrac{QK^{\top}}{\sqrt{d_h}} + M\right), \quad
\text{sink}(A) = \operatorname{mean}(A[\dots, 0])$$

**Shapes.**
- `q, k`: `(B, H, N, d_h)` → `probs`: `(B, H, N, N)`.
- sink: select key-0 column `probs[..., 0]` → `(B, H, N)`, then `.mean()` → scalar.

**Why the sink exists.** Softmax forces each query's weights to sum to 1, so a token with nothing to
attend to dumps mass on token 0 (visible to all queries). This correlates with **massive
activations**.

**How gating kills it.** With G1, a token can *close the gate* instead of parking attention on token
0 → sink falls (deep layers most), activations fall too.

**Top 3 pitfalls.**
1. Measuring the query axis instead of the key axis (`probs[..., 0]`, not `probs[:,:,0,:]`).
2. Mishandling masked entries (they're already 0 after softmax).
3. Averaging over the wrong dims — `.mean()` of the key-0 column only.
