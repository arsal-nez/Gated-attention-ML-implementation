# Solution — Complete Gated Attention + Demo

```python
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from gated_attention.attention import GatedSelfAttention


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 64
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    mlp_ratio: int = 4
    dropout: float = 0.0
    use_gate: bool = False


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = cfg.mlp_ratio * cfg.n_embd
        self.fc = nn.Linear(cfg.n_embd, hidden, bias=False)
        self.proj = nn.Linear(hidden, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = GatedSelfAttention(cfg.n_embd, cfg.n_head, use_gate=cfg.use_gate)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GatedGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight          # weight tying
        self.apply(self._init)
    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos)[None, :, :])
        for blk in self.blocks: x = blk(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
    @torch.no_grad()
    def set_record_attn(self, flag):
        for blk in self.blocks: blk.attn.record_attn = flag
    def num_params(self):
        return sum(p.numel() for p in self.parameters())
```

### How it fits together

- **`GPTConfig`** carries every hyperparameter, including `use_gate`. Flipping that one field
  rebuilds the whole model as the baseline or the gated arm — the entire ablation in one boolean.
- **`MLP`** is the standard position-wise network: `D → mlp_ratio·D → D` with GELU. It does the
  per-token "thinking" between attention's token-mixing steps.
- **`Block`** is **pre-LN**: `x + Attn(LN₁(x))` then `x + MLP(LN₂(x))`. The residual adds keep an
  identity path through the whole stack. The attention is `GatedSelfAttention` from Step 4, so the
  gate lives inside every block.
- **`GatedGPT`** assembles embeddings, the block stack, a final norm, and a **weight-tied** head
  (`self.head.weight = self.tok_emb.weight`). `_init` applies small-normal init to every linear and
  embedding. `forward` returns logits and (with targets) a cross-entropy loss.
- **`set_record_attn`** flips the Step-5 recording flag in every block so `demo.py` can read each
  layer's attention probabilities and compute the sink. `num_params` is used to verify the gate adds
  exactly `n_layer · D²` parameters.

The companion **`demo.py`** (repository root) trains `use_gate=False` then `use_gate=True` with the
same seed and data, measures per-layer sink (via `sink_score`) and per-layer max activation (via
forward hooks), and writes `figures/loss_curves.png`, `figures/attention_sink.png`, and
`figures/activations.png`.
