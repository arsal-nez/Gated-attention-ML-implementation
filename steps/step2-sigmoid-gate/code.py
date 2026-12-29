"""Step 2 — The Sigmoid Gate (self-contained solution).

Run `python code.py` for a tiny demonstration.
"""
import torch


def gate_scores(x, W_g):
    """x:(B,N,D), W_g:(D,D) -> g:(B,N,D) in (0,1). g = sigmoid(x @ W_g)."""
    return torch.sigmoid(x @ W_g)


if __name__ == "__main__":
    torch.set_printoptions(precision=6, sci_mode=False)
    x = torch.tensor([[[1., -1.], [0., 2.]]], dtype=torch.float64)
    W_g = torch.eye(2, dtype=torch.float64)
    print(gate_scores(x, W_g))
