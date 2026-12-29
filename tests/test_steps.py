"""Assert every step's self-contained solution matches the reference library.

Run: python tests/test_steps.py   (exit code 0 = all pass)

The reference implementation in `gated_attention/` is ground truth. Each step's
`steps/stepN-.../code.py` is loaded and checked against it on random float64
inputs, plus the exact gen_examples numbers are re-verified as a regression.
"""
import importlib.util
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gated_attention import attention as ref
from gated_attention.model import GatedGPT, GPTConfig

f64 = torch.float64
_passed = 0


def check(name, cond):
    global _passed
    if not cond:
        raise AssertionError(f"FAIL: {name}")
    _passed += 1
    print(f"  ok  {name}")


def close(name, a, b, tol=1e-9):
    check(name, torch.allclose(a, b, atol=tol, rtol=0))


def load_step(step_dir, modname):
    path = os.path.join(ROOT, "steps", step_dir, "code.py")
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    torch.manual_seed(0)

    # ---- Step 1: scaled dot-product attention ----------------------------
    print("step 1: scaled dot-product attention")
    s1 = load_step("step1-scaled-dot-product-attention", "s1")
    q = torch.randn(2, 3, 5, 4, dtype=f64)
    k = torch.randn(2, 3, 5, 4, dtype=f64)
    v = torch.randn(2, 3, 5, 4, dtype=f64)
    q0 = q.clone()
    out = s1.scaled_dot_product_attention(q, k, v, causal=True)
    close("matches reference", out, ref.scaled_dot_product_attention(q, k, v, True))
    check("shape preserved", tuple(out.shape) == (2, 3, 5, 4))
    check("dtype preserved", out.dtype == f64)
    check("input not modified", torch.equal(q, q0))

    # ---- Step 2: sigmoid gate --------------------------------------------
    print("step 2: sigmoid gate")
    s2 = load_step("step2-sigmoid-gate", "s2")
    x = torch.randn(2, 6, 8, dtype=f64)
    Wg = torch.randn(8, 8, dtype=f64)
    g = s2.gate_scores(x, Wg)
    close("matches reference", g, ref.gate_scores(x, Wg))
    check("in (0,1)", bool((g > 0).all() and (g < 1).all()))

    # ---- Step 3: head-specific gate (G1) ---------------------------------
    print("step 3: head-specific gate (G1)")
    s3 = load_step("step3-head-specific-gate", "s3")
    attn_out = torch.randn(2, 6, 8, dtype=f64)
    close("matches reference",
          s3.apply_head_specific_gate(attn_out, x, Wg),
          ref.apply_head_specific_gate(attn_out, x, Wg))

    # ---- Step 4: gated attention block -----------------------------------
    print("step 4: gated attention block")
    s4 = load_step("step4-gated-attention-block", "s4")
    dim, heads = 8, 2
    x4 = torch.randn(2, 5, dim, dtype=f64)

    # functional form vs a reference pipeline built from the ref functions
    Wq, Wk, Wv, Wo = (torch.randn(dim, dim, dtype=f64) for _ in range(4))
    Wg4 = torch.randn(dim, dim, dtype=f64)

    def ref_fn(x_, Wq, Wk, Wv, Wo, Wg_, H):
        B, N, D = x_.shape
        dh = D // H
        hd = lambda t: (x_ @ t).view(B, N, H, dh).transpose(1, 2)
        a = ref.scaled_dot_product_attention(hd(Wq), hd(Wk), hd(Wv), True)
        a = a.transpose(1, 2).contiguous().view(B, N, D)
        a = a * torch.sigmoid(x_ @ Wg_)
        return a @ Wo

    close("gated_attn_fn matches reference pipeline",
          s4.gated_attn_fn(x4, Wq, Wk, Wv, Wo, Wg4, heads),
          ref_fn(x4, Wq, Wk, Wv, Wo, Wg4, heads))

    # module vs reference module with identical weights
    m_ref = ref.GatedSelfAttention(dim, heads, use_gate=True).double()
    m_s4 = s4.GatedSelfAttention(dim, heads, use_gate=True).double()
    m_s4.load_state_dict(m_ref.state_dict())
    m_ref.eval(); m_s4.eval()
    with torch.no_grad():
        close("module matches reference module", m_s4(x4), m_ref(x4))

    # use_gate=False reproduces the exact ungated baseline
    mb = s4.GatedSelfAttention(dim, heads, use_gate=False).double()
    mb.eval()
    check("baseline builds no gate", not hasattr(mb, "g_proj"))
    with torch.no_grad():
        qh = mb._split_heads(mb.q_proj(x4))
        kh = mb._split_heads(mb.k_proj(x4))
        vh = mb._split_heads(mb.v_proj(x4))
        a = ref.scaled_dot_product_attention(qh, kh, vh, True)
        a = a.transpose(1, 2).contiguous().view(x4.shape)
        close("use_gate=False == o_proj(SDPA)", mb(x4), mb.o_proj(a))

    # ---- Step 5: attention-sink metric -----------------------------------
    print("step 5: attention-sink metric")
    s5 = load_step("step5-attention-sink-metric", "s5")
    close("attention_probs matches reference",
          s5.attention_probs(q, k, True), ref.attention_probs(q, k, True))
    probs = ref.attention_probs(q, k, True)
    rows = probs.sum(dim=-1)
    close("rows sum to 1", rows, torch.ones_like(rows))
    check("sink_score matches reference",
          abs(float(s5.sink_score(probs)) - float(ref.sink_score(probs))) < 1e-12)

    # exact gen_examples regression for step 5
    qe = torch.tensor([[[[1., 0.], [0., 1.], [1., 1.]]]], dtype=f64)
    pe = ref.attention_probs(qe, qe, True)
    check("sink score exact example",
          abs(float(ref.sink_score(pe)) - 0.5261645096436888) < 1e-12)

    # ---- Step 6: complete gated attention --------------------------------
    print("step 6: complete gated attention")
    s6 = load_step("step6-complete-gated-attention", "s6")
    torch.manual_seed(0)
    g_pkg = GatedGPT(GPTConfig(use_gate=True))
    torch.manual_seed(0)
    g_s6 = s6.GatedGPT(s6.GPTConfig(use_gate=True))
    check("step6 param count == package", g_s6.num_params() == g_pkg.num_params())
    idx = torch.randint(0, 65, (2, 16))
    g_pkg.eval(); g_s6.eval()
    with torch.no_grad():
        lp, _ = g_pkg(idx)
        ls, _ = g_s6(idx)
    close("step6 logits == package", ls, lp, tol=1e-6)

    base = GatedGPT(GPTConfig(use_gate=False))
    gate = GatedGPT(GPTConfig(use_gate=True))
    cfg = GPTConfig()
    expected_delta = cfg.n_layer * cfg.n_embd * cfg.n_embd  # one D×D gate per layer
    check("gate adds exactly n_layer * D*D params",
          gate.num_params() - base.num_params() == expected_delta)
    _, loss = gate(idx, idx)
    check("forward loss is finite", math.isfinite(float(loss.detach())))

    print(f"\nAll {_passed} checks passed.")


if __name__ == "__main__":
    main()
