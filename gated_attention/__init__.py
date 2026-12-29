"""Gated Attention — a from-scratch PyTorch reimplementation.

Reproduces the G1 head-specific, elementwise, multiplicative sigmoid gate from
"Gated Attention for Large Language Models: Non-linearity, Sparsity, and
Attention-Sink-Free" (Qiu et al., NeurIPS 2025, arXiv:2505.06708).
"""

from .attention import (
    scaled_dot_product_attention,
    gate_scores,
    apply_head_specific_gate,
    GatedSelfAttention,
    attention_probs,
    sink_score,
)
from .model import GPTConfig, GatedGPT, MLP, Block

__all__ = [
    "scaled_dot_product_attention",
    "gate_scores",
    "apply_head_specific_gate",
    "GatedSelfAttention",
    "attention_probs",
    "sink_score",
    "GPTConfig",
    "GatedGPT",
    "MLP",
    "Block",
]
