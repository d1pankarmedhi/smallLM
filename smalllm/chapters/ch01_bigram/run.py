"""Chapter 01: the counting bigram model.

    python -m smalllm.chapters.ch01_bigram.run --corpus data/tinystories_valid.txt

No gradients, no optimizer. Count every adjacent token pair in the training
split, turn the counts into probabilities, and read off the bits per byte on
the held-out slice. This is the simplest language model there is, and it is
already a real baseline: it learned something from data, and its score sets
the bar the neural models have to clear.

Smoothing: a pair never seen in training would get probability zero, so each
conditional backs off to the unigram distribution:

    p(next | prev) = (count(prev, next) + alpha * p_unigram(next)) / (count(prev) + alpha)
"""

import argparse
import math
import time
from collections import defaultdict

import torch

from smalllm.core.config import TrainConfig
from smalllm.core.data import Corpus
from smalllm.core.metrics import bpb_from_nats, uniform_bpb
from smalllm.core.results import base_result, write_result
from smalllm.core.tokenizer import Tokenizer

LN2 = math.log(2)


class BigramModel:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.unigram = None
        self.rows = None
        self.vocab_size = 0

    def fit(self, tokens: torch.Tensor):
        v = int(tokens.max()) + 1
        self.vocab_size = v
        counts = torch.bincount(tokens, minlength=v).double()
        # Laplace-smoothed unigram distribution, the backoff target.
        self.unigram = (counts + 1.0) / (counts.sum() + v)
        prev = tokens[:-1].tolist()
        nxt = tokens[1:].tolist()
        rows = defaultdict(dict)
        for p, n in zip(prev, nxt):
            row = rows[p]
            row[n] = row.get(n, 0) + 1
        self.rows = rows
        return self

    def log_prob(self, prev: int, nxt: int) -> float:
        """log p(nxt | prev) with backoff to the unigram distribution."""
        row = self.rows.get(prev)
        base = float(self.unigram[nxt])
        if not row:
            return math.log(base)
        total = sum(row.values())
        c = row.get(nxt, 0)
        prob = (c + self.alpha * base) / (total + self.alpha)
        return math.log(prob)

    @torch.no_grad()
    def evaluate_nats(self, tokens: torch.Tensor) -> float:
        pairs = list(zip(tokens[:-1].tolist(), tokens[1:].tolist()))
        total = 0.0
        for p, n in pairs:
            total += -self.log_prob(p, n)
        return total / len(pairs)

    def sample(self, prompt_ids: list[int], max_new_tokens: int, seed: int = 1337) -> list[int]:
        gen = torch.Generator().manual_seed(seed)
        ids = list(prompt_ids)
        for _ in range(max_new_tokens):
            prev = ids[-1]
            row = self.rows.get(prev, {})
            if not row:
                probs = self.unigram.clone()
            else:
                probs = self.unigram.clone() * self.alpha
                for token, count in row.items():
                    probs[token] += count
                probs = probs / probs.sum()
            nxt = int(torch.multinomial(probs, 1, generator=gen))
            ids.append(nxt)
        return ids


def main():
    parser = argparse.ArgumentParser(description="Chapter 01: counting bigram")
    parser.add_argument("--corpus", default="data/tinystories_valid.txt")
    parser.add_argument("--val-frac", type=float, default=TrainConfig.val_frac)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--sample-tokens", type=int, default=80)
    args = parser.parse_args()

    t0 = time.time()
    tokenizer = Tokenizer()
    corpus = Corpus(args.corpus, tokenizer, args.val_frac)
    model = BigramModel(alpha=args.alpha).fit(corpus.train)
    nats = model.evaluate_nats(corpus.val[:200_000])
    bpb = bpb_from_nats(nats, corpus.bytes_per_token)
    wall = time.time() - t0

    n_pairs = sum(len(r) for r in model.rows.values())
    print(f"corpus            {args.corpus}")
    print(f"train tokens      {corpus.n_train:,}")
    print(f"distinct bigrams  {n_pairs:,}")
    print(f"uniform BPB       {uniform_bpb(tokenizer.vocab_size, corpus.bytes_per_token):.4f}")
    print(f"bigram BPB        {bpb:.4f}   ({nats:.4f} nats/token, alpha={args.alpha})")
    print(f"wall time         {wall:.1f}s")
    print()

    prompt = "Once upon a time"
    ids = model.sample(tokenizer.encode(prompt), args.sample_tokens, seed=args.seed)
    text = tokenizer.decode(ids)
    print("sample:")
    print(text[:300])

    payload = base_result(
        "ch01_bigram",
        args.seed,
        {"corpus_path": args.corpus, "val_frac": args.val_frac, "alpha": args.alpha},
        "cpu",
    )
    payload.update(
        {
            "params": n_pairs,
            "steps": 0,
            "tokens_seen": corpus.n_train,
            "uniform_bpb": round(uniform_bpb(tokenizer.vocab_size, corpus.bytes_per_token), 4),
            "bytes_per_token": round(corpus.bytes_per_token, 4),
            "final": {"val_bpb": round(bpb, 4), "val_nats": round(nats, 5)},
            "wall_time_s": round(wall, 1),
            "samples": [{"prompt": prompt, "text": text}],
        }
    )
    path = write_result("ch01_bigram", args.seed, payload, args.results_dir)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
