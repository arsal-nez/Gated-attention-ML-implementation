"""Step 3 — Head-Specific Gate on the SDPA Output, position G1 (self-contained).

Run `python code.py` for a tiny demonstration.
"""
import torch


def gate_scores(x, W_g):
    """x:(B,N,D), W_g:(D,D) -> g:(B,N,D) in (0,1). g = sigmoid(x @ W_g)."""
    return torch.sigmoid(x @ W_g)


def apply_head_specific_gate(attn_out, x, W_g):
    """attn_out:(B,N,D) merged SDPA output; x:(B,N,D); W_g:(D,D).
    Returns attn_out * sigmoid(x @ W_g), elementwise and head-specific."""
    return attn_out * gate_scores(x, W_g)


if __name__ == "__main__":
    torch.set_printoptions(precision=6, sci_mode=False)
    attn_out = torch.tensor([[[2., 4.], [-1., 1.]]], dtype=torch.float64)
    x = torch.tensor([[[0., 0.], [1., -1.]]], dtype=torch.float64)
    W_g = torch.eye(2, dtype=torch.float64)
    print(apply_head_specific_gate(attn_out, x, W_g))
