"""Chapter 00: the instrument.

Before any model, establish what is being measured:

    python -m smalllm.chapters.ch00_metric.run --corpus data/tinystories_valid.txt

Prints the corpus size, bytes per token, the bits-per-byte (BPB) of a model
that guesses uniformly over the vocabulary, and the BPB of a unigram model
that guesses by token frequency. The second number is the first real baseline
every later chapter has to beat. Nothing here is trained.
"""

import argparse
import math

import torch

from smalllm.core.config import TrainConfig
from smalllm.core.data import Corpus, read_text
from smalllm.core.metrics import bpb_from_nats, uniform_bpb
from smalllm.core.results import base_result, write_result
from smalllm.core.tokenizer import Tokenizer

LN2 = math.log(2)


def unigram_nats(train_tokens: torch.Tensor, val_tokens: torch.Tensor, vocab_size: int) -> float:
    """Cross entropy of the frequency model p(t) = count(t) / N, with Laplace smoothing."""
    counts = torch.bincount(train_tokens, minlength=vocab_size).double()
    probs = (counts + 1.0) / (counts.sum() + vocab_size)
    return float(-torch.log(probs[val_tokens]).mean())


def main():
    parser = argparse.ArgumentParser(description="Chapter 00: metric and baselines")
    parser.add_argument("--corpus", default="data/tinystories_valid.txt")
    parser.add_argument("--val-frac", type=float, default=TrainConfig.val_frac)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    args = parser.parse_args()

    tokenizer = Tokenizer()
    corpus = Corpus(args.corpus, tokenizer, args.val_frac)
    vocab = tokenizer.vocab_size

    uni_nats = unigram_nats(corpus.train, corpus.val, vocab)
    uni_bpb = bpb_from_nats(uni_nats, corpus.bytes_per_token)
    flat_bpb = uniform_bpb(vocab, corpus.bytes_per_token)

    print(f"corpus            {args.corpus}")
    print(f"vocabulary        {vocab:,} tokens")
    print(f"train tokens      {corpus.n_train:,}")
    print(f"val tokens        {corpus.n_val:,}")
    print(f"val bytes         {corpus.val_bytes:,}")
    print(f"bytes per token   {corpus.bytes_per_token:.4f}")
    print()
    print(f"uniform BPB       {flat_bpb:.4f}   (guessing evenly over {vocab:,} tokens)")
    print(f"unigram BPB       {uni_bpb:.4f}   ({uni_nats:.4f} nats/token by token frequency)")
    print()
    print("Every later chapter is judged against these two numbers on the same split.")

    payload = base_result(
        "ch00_metric",
        args.seed,
        {"corpus_path": args.corpus, "val_frac": args.val_frac},
        "cpu",
    )
    payload.update(
        {
            "params": 0,
            "steps": 0,
            "tokens_seen": 0,
            "n_train_tokens": corpus.n_train,
            "n_val_tokens": corpus.n_val,
            "val_bytes": corpus.val_bytes,
            "bytes_per_token": round(corpus.bytes_per_token, 4),
            "vocab_size": vocab,
            "uniform_bpb": round(flat_bpb, 4),
            "unigram_bpb": round(uni_bpb, 4),
            "final": {"val_bpb": round(uni_bpb, 4), "val_nats": round(uni_nats, 5)},
            "samples": [],
        }
    )
    path = write_result("ch00_metric", args.seed, payload, args.results_dir)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
