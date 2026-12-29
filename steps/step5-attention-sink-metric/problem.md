# The Attention-Sink Metric

**Step 5 of 6 · Difficulty: Medium**

Implement the **attention-sink measurement**. First, `attention_probs(q, k, causal=True)` returns
the causal attention probability matrix of shape `(B, H, N, N)` from `q, k` of shape
`(B, H, N, d_h)`. Then `sink_score(probs)` returns a scalar: the **mean attention mass placed on
key position 0** across every query, head, and batch element. Return PyTorch tensors in the dtype of
`q`; do not modify the input tensors.

## Equation

$$
A = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_h}} + M\right), \qquad
\text{sink}(A) = \operatorname{mean}\big(A[\dots, 0]\big)
$$

$A[\dots, 0]$ selects the **key-0 column** for every (batch, head, query); its mean is the sink
score. Here `q, k` are `(B, H, N, d_h)`; `probs` is `(B, H, N, N)` with each query row summing to 1.

## Visualization

A single column highlighted in the `N × N` attention grid — the leftmost (key 0) column — with its
average height, across all rows/heads/batches, reported as one number. A tall column is a strong
sink.

## Examples

**Example 1 (probabilities).** `q = k = [[1,0],[0,1],[1,1]]` (one batch, one head), causal:

```
[[[[1.0, 0.0, 0.0],
   [0.33023845067334306, 0.6697615493266569, 0.0],
   [0.24825507825772308, 0.24825507825772308, 0.5034898434845538]]]]
```

**Example 2 (sink score).** The key-0 column of the matrix above is
`[1.0, 0.33023845, 0.24825508]`; its mean is:

```
0.5261645096436888
```

Explanation: $(1.0 + 0.3302 + 0.2483)/3 = 0.5262$. Token 0 is forced to attend entirely to itself,
and later tokens still send substantial mass to key 0 — a sink.

## Hints

- **Hint 1.** `attention_probs` is Step 1 without the final `@ v`: compute scaled, masked scores and
  return `softmax(scores, dim=-1)`.
- **Hint 2.** The sink is on the **key** axis, which is the **last** axis of `probs`. Select it with
  `probs[..., 0]`.
- **Hint 3.** `sink_score` averages over everything that remains — batch, head, and query — so just
  take `.mean()` of `probs[..., 0]`.

## Requirements

- Use PyTorch.
- `attention_probs` returns `(B, H, N, N)` in the dtype of `q`, rows summing to 1, causal mask
  applied.
- `sink_score` returns the scalar mean of the key-0 column.
- Do not modify the input tensors.

## Constraints

- `q, k` are tensors with shape `(B, H, N, d_h)` and dtype float32 or float64; `probs` is
  `(B, H, N, N)`.
- Public cases and custom Run inputs are float64.
