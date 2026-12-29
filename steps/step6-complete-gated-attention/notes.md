# Notes — Complete Gated Attention + Demo

**Takeaway.** `GatedGPT` is a pre-LN decoder Transformer whose attention is `GatedSelfAttention`. A
single `use_gate` flag defines the whole baseline-vs-gated ablation.

**Equation (per block).**
$$x \leftarrow x + \operatorname{Attn}(\operatorname{LN}_1(x)); \quad
x \leftarrow x + \operatorname{MLP}(\operatorname{LN}_2(x))$$
Head: $\text{logits} = \operatorname{LN}_f(x)\,W_{\text{emb}}^{\top}$ (weight tying).

**Shapes.** `idx:(B,T)` → `logits:(B,T,vocab)`; loss is scalar cross-entropy with targets.

**Clean ablation.** Seed **both** arms identically and share the batch generator; the gate is the
only difference. Gate cost = `n_layer · D²` params (e.g. `4·128² = 65,536`).

**Three figures.** (1) val loss — gated ≈ or < baseline; (2) **attention sink vs layer** (hero) —
baseline rises deep, gated stays low; (3) max activation vs layer — gated lower.

**Scale caveat.** Paper: 1.7B–15B params, 3.5T tokens. Here: tiny. Validate the **mechanism**, not
the benchmark numbers. Report what the run actually shows.

**Top 3 pitfalls.**
1. Different seeds/data between arms (confounds everything).
2. Training too short to separate noisy curves (try `--iters 1000`).
3. Reading the sink from flash attention (no probs materialized) instead of the manual path.
