# Complete Gated Attention + Demo

**Step 6 of 6 · Difficulty: Hard**

Assemble the full **`GatedGPT`** language model and run the ablation. Build a pre-LN Transformer:
token + position embeddings, a stack of `n_layer` blocks (each = gated self-attention + MLP with
residual connections), a final LayerNorm, and a weight-tied linear head. A forward pass maps token
ids `(B, T)` to logits `(B, T, vocab_size)` (and a cross-entropy loss when targets are given). The
single `use_gate` flag on `GPTConfig` toggles the **entire model** between the baseline and gated
arms. Then train both arms with the same seed and data and measure the attention sink and massive
activations per layer.

## Equation

For each pre-LN block:

$$
x \leftarrow x + \operatorname{GatedAttn}(\operatorname{LN}_1(x)), \qquad
x \leftarrow x + \operatorname{MLP}(\operatorname{LN}_2(x))
$$

and the head logits are $\text{logits} = \operatorname{LN}_f(x)\, W_{\text{emb}}^{\top}$ (weight
tying: the LM head reuses the token-embedding matrix).

Here `n_layer` is the number of blocks, `n_embd = D`, `n_head = H`, `block_size` the max context,
`vocab_size` the number of tokens.

## Visualization

A vertical stack: `ids → tok_emb + pos_emb → [LN → GatedAttn → +] [LN → MLP → +] × n_layer →
LN_f → tied head → logits`, with `use_gate` highlighting the gate branch inside every attention
sub-layer.

## Examples

**Example 1 (parameter count).** At the tiny default (`n_layer=4, n_head=4, n_embd=128, block=64,
vocab=65`), the gated model has exactly `n_layer × D²` more parameters than the baseline — one extra
`(D, D)` gate projection per layer (`4 × 128 × 128 = 65,536` extra params). The gate is cheap.

**Example 2 (toggle = clean ablation).** `GatedGPT(GPTConfig(use_gate=False))` and
`GatedGPT(GPTConfig(use_gate=True))` are identical except for the per-layer gate, so any measured
difference in loss, sink, or activations is attributable to the gate alone.

## Hints

- **Hint 1.** Use a **pre-LN** block: LayerNorm *before* each sub-layer, residual add *after*. This
  is what keeps a deep stack stable to train.
- **Hint 2.** Tie weights: set `self.head.weight = self.tok_emb.weight` so the input and output
  embeddings share one matrix.
- **Hint 3.** Thread `use_gate` from `GPTConfig` all the way into each `GatedSelfAttention`; it is
  the only knob that distinguishes the two experimental arms.

## Requirements

- Use PyTorch.
- `forward(idx, targets=None)` returns `(logits, loss)`; `loss` is cross-entropy when `targets` is
  given, else `None`.
- `use_gate` toggles the whole model between baseline and gated with no other difference.
- Provide a `demo.py` that trains both arms with the same seed/data and writes three figures.
- Do not modify input tensors.

## Constraints

- `idx` is a `long` tensor of shape `(B, T)` with `T ≤ block_size`.
- Runs on CPU in a few minutes at the default tiny scale; uses CUDA automatically if present.
