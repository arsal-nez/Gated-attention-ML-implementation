# Theory — Complete Gated Attention + Demo

Everything so far was a component. This step wires them into a working GPT-style language model and
uses it to run the paper's central experiment in miniature: train an identical pair of models that
differ only by the gate, and watch the attention sink and massive activations diverge.

## What It Is

`GatedGPT` is a standard decoder-only Transformer with one substitution — its attention sub-layer is
the `GatedSelfAttention` from Step 4. Token ids become embeddings, a stack of blocks refines them,
and a weight-tied head turns the final representation into next-token logits. The `use_gate` flag on
`GPTConfig` flows into every block, so one boolean defines the whole ablation.

## Pre-LN Block Structure

Each block is:

$$
x \leftarrow x + \operatorname{Attn}(\operatorname{LN}_1(x)), \qquad
x \leftarrow x + \operatorname{MLP}(\operatorname{LN}_2(x)).
$$

This is **pre-LN**: normalize *before* each sub-layer, then add the sub-layer's output back to the
residual stream. Pre-LN keeps a clean identity path from input to output, so gradients flow to early
layers without exploding or vanishing — it is why deep Transformers train stably without careful
warmup. (Post-LN, which normalizes after the add, is harder to train deep.) The MLP is a standard
two-layer GELU network with hidden size `mlp_ratio × D`.

## Weight Tying

`self.head.weight = self.tok_emb.weight` makes the output projection reuse the input embedding
matrix. This saves `vocab_size × D` parameters, couples "how a token is represented" with "how it is
predicted," and is a standard, well-tested trick (Press & Wolf) that usually improves small LMs.
Because the head and embedding are the *same* tensor, a gradient from the loss updates both roles at
once.

## How the Single `use_gate` Switch Defines a Clean Ablation

The scientific value of the whole repository rests on this: the baseline and gated models share
*every* other design choice — same initialization scheme, same optimizer, same seed, same data
order, same shapes. Only the per-layer gate differs. So when `demo.py` trains the two arms with
`torch.manual_seed(0)` for *both* and the same `Generator` for batches, any gap in the curves is
caused by the gate and nothing else. Confound the arms — different seeds, different data, an extra
trick in one — and the experiment says nothing.

## What the Three Figures Prove — and What They Do Not

`demo.py` produces three plots:

1. **Validation loss vs iteration.** Hypothesis: gated matches or slightly beats baseline at equal
   compute. *Proves:* the gate does not hurt and the extra capacity is usable. *Does not prove:* the
   paper's ≈0.2-perplexity headline, which needs far more scale.
2. **Attention sink vs layer** (the hero). Hypothesis: the baseline's sink rises in deeper layers
   while the gated model stays lower. *Proves:* the mechanism — gating gives tokens an alternative
   to parking mass on token 0. *Does not prove:* a specific numeric reduction at production scale.
3. **Max activation vs layer.** Hypothesis: the gated model's peak residual activation is lower.
   *Proves:* the massive-activation side of the same mechanism is suppressed.

### The scale caveat (state it honestly)

The paper measured its gains on **1.7B–15B-parameter** models over **3.5 trillion tokens**. This
demo runs ~hundreds of thousands of parameters on ~1–5M characters for a few hundred iterations. At
that scale you are validating the **qualitative mechanism** (sink removal, suppressed activations,
equal-or-better loss), not reproducing benchmark numbers. Treat the "expected story" as a set of
hypotheses and report what the figures actually show — including runs where a curve is noisy or the
gap is small. Honest negative or weak results at tiny scale are expected and fine.

## Paper Context

The paper's core experiment is exactly this controlled pair — baseline vs a single gate insertion —
scaled up; the demo is its honest, runnable miniature.

## Numerical Example

At the default config the baseline has `P` parameters and the gated model has `P + n_layer·D²` —
here `+4·128² = +65,536`, a tiny fraction of the total. A forward pass on `idx : (2, 16)` returns
`logits : (2, 16, 65)` and, with targets, a finite scalar cross-entropy loss. The `test_steps.py`
suite checks that the step-6 model reproduces the package model bit-for-bit under the same seed and
that the gate adds *exactly* `n_layer·D²` parameters.

## Pitfalls

- **Different seeds or data between the arms.** The single most important control. Seed both models
  and share the batch generator, or the comparison is meaningless.
- **Training too short to separate the curves.** A few hundred iterations at tiny scale can leave
  the arms within noise. Use `--iters 1000` for a cleaner gap, and do not over-claim from a single
  noisy run.
- **Reading the sink from a fused/flash attention path.** Flash attention never materializes the
  probability matrix, so there is nothing to measure. The demo uses the manual `attention_probs`
  path (Step 5) precisely so the sink is observable.
