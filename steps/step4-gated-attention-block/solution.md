# Solution — Gated Attention Block

```python
import math
import torch
import torch.nn as nn


class GatedSelfAttention(nn.Module):
    """y = (gate(x) * SDPA(Q,K,V)) W_o. use_gate=False recovers the baseline."""
    def __init__(self, dim, num_heads, use_gate=True, bias=False):
        super().__init__()
        assert dim % num_heads == 0
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.use_gate = use_gate
        self.q_proj = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(dim, dim, bias=bias)
        self.v_proj = nn.Linear(dim, dim, bias=bias)
        self.o_proj = nn.Linear(dim, dim, bias=bias)
        if use_gate:
            self.g_proj = nn.Linear(dim, dim, bias=bias)
        self.record_attn = False
        self.last_probs = None

    def _split_heads(self, t):
        B, N, D = t.shape
        return t.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x):
        B, N, D = x.shape
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))
        if self.record_attn:
            self.last_probs = attention_probs(q, k, causal=True).detach()
        attn = scaled_dot_product_attention(q, k, v, causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, N, D)
        if self.use_gate:
            attn = apply_head_specific_gate(attn, x, self.g_proj.weight.t())
        return self.o_proj(attn)
```

A pure-functional form is used for grading (identical math, explicit weight matrices):

```python
def gated_attn_fn(x, Wq, Wk, Wv, Wo, Wg, num_heads):
    B, N, D = x.shape; dh = D // num_heads
    heads = lambda t: (x @ t).view(B, N, num_heads, dh).transpose(1, 2)
    a = scaled_dot_product_attention(heads(Wq), heads(Wk), heads(Wv), True)
    a = a.transpose(1, 2).contiguous().view(B, N, D) * torch.sigmoid(x @ Wg)
    return a @ Wo
```

### Line by line (the module)

- **`__init__`** builds four `(D, D)` projections (`q/k/v/o`), all bias-free, and — only when
  `use_gate=True` — the gate projection `g_proj`. Omitting `g_proj` in the baseline is what makes
  the two arms differ *only* by the gate. `record_attn`/`last_probs` are hooks used in Step 5.
- **`_split_heads`** turns `(B, N, D)` into `(B, N, H, d_h)` then transposes to `(B, H, N, d_h)` so
  each head is an independent attention problem.
- **forward**: project and split Q, K, V. If recording, stash the attention probabilities
  (Step 5). Run causal SDPA (Step 1), then **merge** heads with
  `transpose(1,2).contiguous().view(B, N, D)` — the exact inverse of the split.
- `self.g_proj.weight.t()` passes the gate weight as the `(D, D)` matrix `W_g`. `nn.Linear` stores
  its weight as `(out, in)` and computes `x @ weight.t()`; transposing here means
  `apply_head_specific_gate` multiplies `x @ W_g` consistently with Steps 2–3.
- The gate (Step 3) is applied to the merged output **before** `o_proj`. When `use_gate=False` the
  multiply is skipped entirely, so the return is plain `o_proj(attn)` — the exact baseline.
- No input is mutated: every op allocates, and the result keeps `x`'s dtype.
