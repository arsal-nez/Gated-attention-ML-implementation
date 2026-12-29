# Gated Attention — a from-scratch PyTorch learning track

A complete, from-scratch PyTorch reimplementation of **Gated Attention**, packaged as a
6-step learning track in the style of [TensorTonic](https://tensortonic.com) — every step has
a **Problem**, **Theory**, **Solution**, and **Notes**, plus runnable **Code**. Ships with a
runnable demonstration (baseline vs gated) and a self-contained interactive HTML page.

> Based on **"Gated Attention for Large Language Models: Non-linearity, Sparsity, and
> Attention-Sink-Free"** — Qiu et al., NeurIPS 2025 **Best Paper**
> ([arXiv:2505.06708](https://arxiv.org/abs/2505.06708)).
> Official code: <https://github.com/qiuzh20/gated_attention>.

---

## The idea in one sentence

Apply a **head-specific sigmoid gate after the Scaled Dot-Product Attention (SDPA) output**
(position **G1**) and the model trains more stably, extrapolates to longer contexts, and loses
its **attention sink** — all for the price of one extra `D×D` projection.

```
g   = sigmoid(x @ W_g)      # (B, N, D), every entry in (0, 1)
Y'  = Y * g                 # Y = SDPA output, merged heads; elementwise, head-specific
out = Y' @ W_o
```

The baseline is the *same* module with the gate removed (`Y' = Y`). That single switch
(`use_gate`) is the only difference between the two arms of every experiment here.

---

## Quick start

```bash
git clone https://github.com/arsal-nez/Gated-attention-ML-implementation.git
cd Gated-attention-ML-implementation
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                      # CPU wheel is fine
# If plain install pulls a huge CUDA build and you only have CPU:
# pip install torch --index-url https://download.pytorch.org/whl/cpu

python tests/gen_examples.py   # prints the exact float64 numbers used in the step Examples
python tests/test_steps.py     # asserts every step matches the reference implementation
python demo.py                 # trains baseline vs gated, writes figures/*.png
```

Everything runs on **CPU in a few minutes** at the default tiny scale (4 layers, 4 heads,
d=128, block=64). If CUDA is present it is used automatically. Tested on an HP Victus
(8 GB RAM, laptop GPU / CPU); it never assumes a datacenter GPU.

---

## The six steps

Each lives in `steps/stepN-.../` with `problem.md`, `theory.md`, `solution.md`, `notes.md`,
and a runnable `code.py`.

| # | Step | Difficulty | What you build |
|---|------|-----------|----------------|
| 1 | [Scaled Dot-Product Attention](steps/step1-scaled-dot-product-attention) | Easy   | Causal SDPA — the baseline attention |
| 2 | [The Sigmoid Gate](steps/step2-sigmoid-gate)                              | Easy   | `g = sigmoid(x @ W_g)`, a learned input-dependent multiplier in (0,1) |
| 3 | [Head-Specific Gate on the SDPA Output (G1)](steps/step3-head-specific-gate) | Medium | `Y * sigmoid(x @ W_g)` — the heart of the paper |
| 4 | [Gated Attention Block](steps/step4-gated-attention-block)                | Medium | A full multi-head gated self-attention sub-layer |
| 5 | [Attention-Sink Metric](steps/step5-attention-sink-metric)                | Medium | Measure mean attention mass on token 0 |
| 6 | [Complete Gated Attention + demo](steps/step6-complete-gated-attention)   | Hard   | Assemble `GatedGPT` and run the ablation |

---

## Repository layout

```
gated_attention/      reference library (ground truth)
  attention.py          steps 1-5 core
  model.py              step 6 GatedGPT + GPTConfig
  data.py               tiny self-contained char corpus
steps/                  the 6-step track (problem/theory/solution/notes + code.py)
tests/
  gen_examples.py       computes the exact example outputs
  test_steps.py         asserts each step matches the reference
demo.py                 trains baseline vs gated, writes figures/
figures/                generated PNGs
web/index.html          interactive TensorTonic-style page (opens offline)
```

---

## The demonstration

`python demo.py` trains a **baseline** (`use_gate=False`) and a **gated** (`use_gate=True`)
model with the **same seed and data**, then measures, per layer, the attention-sink score
(mean mass on token 0) and the max residual-stream activation. It writes three figures:

| Validation loss | Attention sink (the hero figure) | Massive activations |
|---|---|---|
| ![loss curves](figures/loss_curves.png) | ![attention sink](figures/attention_sink.png) | ![activations](figures/activations.png) |

### Honest interpretation (scale caveat)

<!-- INTERPRETATION -->
In the committed run (`python demo.py --iters 1000`, CPU, same seed for both arms), the two models
converge to essentially the same validation loss — baseline **0.283**, gated **0.277** — with the
curves overlapping after ~150 iterations. So the gate costs almost nothing (one `D×D` projection per
layer, +65,536 params here) and does not hurt: **equal loss at equal cost**, as hoped.

The mechanism figures are where the gate shows up. In **massive activations**, the gated model's
peak residual activation is lower in the early layers and sharply lower in the final layer
(≈ **103 → 71** max |activation| at layer 4), a clean suppression of the activation spike. In
**attention sink**, the gated model keeps more mass off token 0 in the deeper layers (2–4): the
baseline sink **peaks at layer 3** while the gated model **dips to its minimum there** — the clearest
gap — though at layer 1 the gated sink is slightly higher. That mixed-but-mostly-supportive sink
result is exactly what to expect at this toy scale: the qualitative mechanism (lower sink deep,
suppressed massive activations, no loss penalty) is visible, while the magnitudes are small and
noisy. Numbers vary run to run and machine to machine; re-run `demo.py` to regenerate the figures.
<!-- /INTERPRETATION -->

**Scale caveat.** The paper's headline gains (≈0.2 perplexity, ≈2 points on MMLU, large RULER
improvements) were measured on **1.7B–15B-parameter** models trained on **3.5 trillion
tokens**. This repository runs at roughly **1–5M characters** and a few hundred thousand
parameters. At this scale you validate the **mechanism** — attention-sink removal, suppressed
massive activations, and equal-or-better loss at equal cost — **not** the benchmark numbers.
Treat the "expected story" as hypotheses and read what the figures actually show.

---

## What the paper explored (so the Theory is accurate)

- **Gate position:** after Q (G4), after K (G3), after V (G2), after the **SDPA output (G1 — the
  winner)**, and after the output projection (G5).
- **Granularity:** elementwise (per-dimension) vs headwise (one scalar per head).
- **Sharing:** head-specific vs head-shared. **Form:** multiplicative (sigmoid) vs additive (SiLU).
- **Default / best:** G1, head-specific, multiplicative, **elementwise**, sigmoid.

The authors attribute the gains to (1) **non-linearity** — the gate breaks the low-rank linear
value→output map — and (2) **query-dependent sparsity** — sparse, input-dependent gate scores
let a token *close the gate* instead of dumping attention onto token 0, which removes the sink
and the massive activations and improves long-context extrapolation.

---

## License & attribution

An educational reimplementation. The research and the reference design are the work of the
Qwen Team (Alibaba) and collaborators; see the paper and the official repository above.
