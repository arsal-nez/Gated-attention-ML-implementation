import random

_SUBJECTS = ["the cat", "a dog", "my friend", "the king", "an owl", "the river"]
_VERBS = ["sees", "finds", "follows", "fears", "loves", "watches"]
_OBJECTS = ["the moon", "a stone", "the garden", "an old song", "the sea", "a small key"]
_CONJ = ["and", "but", "then", "so", "because"]

def build_corpus(n_sentences=4000, seed=1337):
    rng = random.Random(seed)
    out = []
    for _ in range(n_sentences):
        parts = [rng.choice(_SUBJECTS), rng.choice(_VERBS), rng.choice(_OBJECTS)]
        if rng.random() < 0.5:
            parts += [rng.choice(_CONJ), rng.choice(_SUBJECTS),
                      rng.choice(_VERBS), rng.choice(_OBJECTS)]
        out.append(" ".join(parts) + ".")
    return "\n".join(out) + "\n"

class CharDataset:
    def __init__(self, text, block_size=64, val_frac=0.1):
        import torch
        chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.vocab_size = len(chars)
        self.block_size = block_size
        data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        n = int((1 - val_frac) * len(data))
        self.train, self.val = data[:n], data[n:]
    def get_batch(self, split, batch_size, device="cpu", generator=None):
        import torch
        data = self.train if split == "train" else self.val
        ix = torch.randint(len(data) - self.block_size - 1, (batch_size,), generator=generator)
        x = torch.stack([data[i:i + self.block_size] for i in ix])
        y = torch.stack([data[i + 1:i + 1 + self.block_size] for i in ix])
        return x.to(device), y.to(device)
