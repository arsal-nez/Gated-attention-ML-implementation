import math, torch, sys, os
torch.set_printoptions(precision=6, sci_mode=False)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gated_attention.attention import (scaled_dot_product_attention, gate_scores,
    apply_head_specific_gate, attention_probs, sink_score)
f64 = torch.float64
def show(n, t): print(f"\n### {n}\n{t.tolist()}")

q = torch.tensor([[[[1.,0.],[0.,1.],[1.,1.]]]], dtype=f64)
k = torch.tensor([[[[1.,0.],[0.,1.],[1.,1.]]]], dtype=f64)
v = torch.tensor([[[[1.,0.],[0.,1.],[2.,2.]]]], dtype=f64)
show("step1 sdpa out", scaled_dot_product_attention(q,k,v,True))
x2 = torch.tensor([[[1.,-1.],[0.,2.]]], dtype=f64); Wg2 = torch.eye(2, dtype=f64)
show("step2 gate scores", gate_scores(x2, Wg2))
attn_out = torch.tensor([[[2.,4.],[-1.,1.]]], dtype=f64)
x3 = torch.tensor([[[0.,0.],[1.,-1.]]], dtype=f64); Wg3 = torch.eye(2, dtype=f64)
show("step3 gated out", apply_head_specific_gate(attn_out, x3, Wg3))
def gated_attn_fn(x, Wq, Wk, Wv, Wo, Wg, num_heads):
    B,N,D = x.shape; dh = D//num_heads
    heads = lambda t: (x @ t).view(B,N,num_heads,dh).transpose(1,2)
    a = scaled_dot_product_attention(heads(Wq), heads(Wk), heads(Wv), True)
    a = a.transpose(1,2).contiguous().view(B,N,D) * torch.sigmoid(x @ Wg)
    return a @ Wo
x4 = torch.tensor([[[1.,0.,-1.,2.],[0.,1.,1.,0.]]], dtype=f64); I4 = torch.eye(4, dtype=f64)
show("step4 gated attn out", gated_attn_fn(x4, I4, I4, I4, I4, torch.zeros(4,4,dtype=f64), 2))
probs = attention_probs(q, k, True); show("step5 attention probs", probs)
print("\n### step5 sink score\n", float(sink_score(probs)))
