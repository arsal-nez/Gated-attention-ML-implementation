# Notes — Gated Attention Block

**Takeaway.** One sub-layer: project → split heads → causal SDPA → merge → **gate (G1)** → `W_o`. A
single `use_gate` switch toggles between gated and the exact baseline.

**Equation.**
$$\text{out} = \big(\operatorname{merge}(\operatorname{SDPA}(Q,K,V)) \odot \sigma(x W_g)\big) W_o$$
With `use_gate=False`: $\text{out} = \operatorname{merge}(\operatorname{SDPA}(Q,K,V))\, W_o$.

**Shapes.**
- `x`: `(B, N, D)`; projections `(D, D)`; `d_h = D/H`.
- split: `(B,N,D)→(B,N,H,d_h)→(B,H,N,d_h)`; merge is the exact inverse (`.contiguous()` before
  `view`).

**Clean ablation.** Build `g_proj` only when `use_gate=True`; skip the gate multiply when off → the
baseline is bit-for-bit standard attention. The gate is the only difference.

**Cost.** One extra `(D,D)` projection = `D²` params/layer, no bias (≈16k at `D=128`).

**Top 3 pitfalls.**
1. A non-toggleable gate (confounds the ablation).
2. Wrong head transpose / missing `.contiguous()` (scrambles heads silently).
3. Gating Q/K/V (G2–G4) or after `W_o` (G5) instead of the merged output (G1).
