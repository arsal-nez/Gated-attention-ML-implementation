import argparse, os, torch
from gated_attention.data import build_corpus, CharDataset
from gated_attention.model import GatedGPT, GPTConfig

def train(cfg, dataset, iters, lr, batch_size, device, seed=0):
    torch.manual_seed(seed)
    model = GatedGPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    gen = torch.Generator().manual_seed(seed)
    hist = []
    for it in range(iters):
        model.train()
        xb, yb = dataset.get_batch("train", batch_size, device, gen)
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if it % 25 == 0 or it == iters - 1:
            model.eval()
            with torch.no_grad():
                vx, vy = dataset.get_batch("val", 64, device, gen)
                _, vloss = model(vx, vy)
            hist.append((it, float(vloss)))
            print(f"[{'gated' if cfg.use_gate else 'base '}] it {it:4d}  val {float(vloss):.4f}")
    return model, hist

@torch.no_grad()
def measure_sink(model, dataset, device):
    from gated_attention.attention import sink_score
    model.eval(); model.set_record_attn(True)
    xb, _ = dataset.get_batch("val", 32, device); model(xb)
    sinks = [float(sink_score(blk.attn.last_probs)) for blk in model.blocks]
    model.set_record_attn(False); return sinks

@torch.no_grad()
def measure_activations(model, dataset, device):
    model.eval(); store = {}; hooks = []
    def mk(i):
        def hook(_m, _in, out): store[i] = out.abs().max().item()
        return hook
    for i, blk in enumerate(model.blocks): hooks.append(blk.register_forward_hook(mk(i)))
    xb, _ = dataset.get_batch("val", 32, device); model(xb)
    for h in hooks: h.remove()
    return [store[i] for i in range(len(model.blocks))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=600); ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch_size", type=int, default=32); ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4); ap.add_argument("--n_embd", type=int, default=128)
    ap.add_argument("--block_size", type=int, default=64); ap.add_argument("--outdir", type=str, default="figures")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)
    ds = CharDataset(build_corpus(), block_size=args.block_size)
    print(f"vocab={ds.vocab_size}  device={device}")
    mk = lambda g: GPTConfig(vocab_size=ds.vocab_size, block_size=args.block_size,
                             n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, use_gate=g)
    base, bh = train(mk(False), ds, args.iters, args.lr, args.batch_size, device, 0)
    gate, gh = train(mk(True), ds, args.iters, args.lr, args.batch_size, device, 0)
    print(f"params base={base.num_params():,} gated={gate.num_params():,}")
    bs, gs = measure_sink(base, ds, device), measure_sink(gate, ds, device)
    ba, ga = measure_activations(base, ds, device), measure_activations(gate, ds, device)
    _plot(args.outdir, bh, gh, bs, gs, ba, ga); print("wrote figures to", args.outdir)

def _plot(outdir, bh, gh, bs, gs, ba, ga):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(6,4)); plt.plot(*zip(*bh),"o-",label="baseline",color="#b00020")
    plt.plot(*zip(*gh),"s-",label="gated",color="#1b5e20"); plt.xlabel("iteration"); plt.ylabel("val loss")
    plt.title("Validation loss"); plt.legend(); plt.tight_layout(); plt.savefig(f"{outdir}/loss_curves.png",dpi=150); plt.close()
    L = list(range(1, len(bs)+1))
    plt.figure(figsize=(6,4)); plt.plot(L,bs,"o-",label="baseline",color="#b00020")
    plt.plot(L,gs,"s-",label="gated",color="#1b5e20"); plt.xlabel("layer"); plt.ylabel("mean attention mass on token 0")
    plt.title("Attention sink: baseline vs gated"); plt.legend(); plt.tight_layout(); plt.savefig(f"{outdir}/attention_sink.png",dpi=150); plt.close()
    plt.figure(figsize=(6,4)); plt.plot(L,ba,"o-",label="baseline",color="#b00020")
    plt.plot(L,ga,"s-",label="gated",color="#1b5e20"); plt.xlabel("layer"); plt.ylabel("max |activation|")
    plt.title("Massive activations: baseline vs gated"); plt.legend(); plt.tight_layout(); plt.savefig(f"{outdir}/activations.png",dpi=150); plt.close()

if __name__ == "__main__":
    main()
