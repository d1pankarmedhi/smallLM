"""Chapter 21: data size and duplication.

How much does more text help, and does repeating the same text count as more
text? This chapter measures both with cheap counting models so the script runs
in seconds on CPU: the Laplace-smoothed unigram from chapter 00 and the
backoff bigram from chapter 01. Neither is trained with gradients.

    python -m smalllm.chapters.ch21_data.run --corpus data/tinystories_valid.txt

The training pool is the first --max-train-tokens tokens of the training
split (default 500,000, so the pure-Python bigram count stays fast). Rows use
10%, 25%, 50% and 100% of that pool, plus the 100% pool repeated 2x and 4x.
Every row is scored on the same held-out slice, the first --val-tokens tokens
of the validation split, and reported in bits per byte (BPB). Effective
epochs is fraction times repeats: 10% of the pool is 0.1 epochs of the full
pool, duplicating all of it twice is 2 epochs.

Repeating tokens does not add information, so the 2x and 4x rows should stay
near the 100% row; the counting models show that directly. The same
experiment with the transformer runs through the shared harness via
scripts/run_chapters.py on a smaller corpus file, for example:

    python scripts/run_chapters.py --chapters ch04_transformer --seeds 1,2,3 \
        --corpus data/tinystories_small.txt

(truncate the corpus to 10%, 25%, 50% and 100%, and build a 2x/4x duplicated
copy of the full file for the duplication rows; the harness trains once per
file and writes results/<chapter>.json).
"""

import argparse

import torch

from smalllm.chapters.ch00_metric.run import unigram_nats
from smalllm.chapters.ch01_bigram.run import BigramModel
from smalllm.core.config import TrainConfig
from smalllm.core.data import Corpus
from smalllm.core.metrics import bpb_from_nats
from smalllm.core.results import base_result, write_result
from smalllm.core.tokenizer import Tokenizer

FRACTIONS = (0.10, 0.25, 0.50, 1.00)
DUP_REPEATS = (2, 4)


def run_row(corpus: Corpus, pool: torch.Tensor, frac: float, repeats: int, val_tokens: torch.Tensor, vocab: int, alpha: float) -> dict:
    n_unique = int(len(pool) * frac)
    train_tokens = pool[:n_unique].repeat(repeats)

    uni = unigram_nats(train_tokens, val_tokens, vocab)
    uni_bpb = bpb_from_nats(uni, corpus.bytes_per_token)

    bigram = BigramModel(alpha=alpha).fit(train_tokens)
    bi = bigram.evaluate_nats(val_tokens)
    bi_bpb = bpb_from_nats(bi, corpus.bytes_per_token)

    return {
        "fraction": frac,
        "repeats": repeats,
        "effective_epochs": round(frac * repeats, 2),
        "train_tokens": int(len(train_tokens)),
        "unigram_nats": round(uni, 5),
        "unigram_bpb": round(uni_bpb, 4),
        "bigram_nats": round(bi, 5),
        "bigram_bpb": round(bi_bpb, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Chapter 21: data size and duplication")
    parser.add_argument("--corpus", default="data/tinystories_valid.txt")
    parser.add_argument("--val-frac", type=float, default=TrainConfig.val_frac)
    parser.add_argument("--max-train-tokens", type=int, default=500_000)
    parser.add_argument("--val-tokens", type=int, default=50_000)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    args = parser.parse_args()

    tokenizer = Tokenizer()
    corpus = Corpus(args.corpus, tokenizer, args.val_frac)
    vocab = tokenizer.vocab_size
    pool = corpus.train[: args.max_train_tokens]
    val_tokens = corpus.val[: args.val_tokens]

    rows = []
    for frac in FRACTIONS:
        rows.append(run_row(corpus, pool, frac, 1, val_tokens, vocab, args.alpha))
    for repeats in DUP_REPEATS:
        rows.append(run_row(corpus, pool, 1.0, repeats, val_tokens, vocab, args.alpha))

    print(f"corpus            {args.corpus}")
    print(f"training pool     {len(pool):,} tokens (first {args.max_train_tokens:,} of train split)")
    print(f"val slice         {len(val_tokens):,} tokens")
    print(f"bytes per token   {corpus.bytes_per_token:.4f}")
    print(f"vocabulary        {vocab:,} tokens")
    print()
    print(f"{'fraction':>8} {'repeats':>7} {'eff. epochs':>11} {'train tokens':>13} {'unigram BPB':>11} {'bigram BPB':>10}")
    for row in rows:
        print(
            f"{row['fraction']:>8.2f} {row['repeats']:>7} {row['effective_epochs']:>11.2f} "
            f"{row['train_tokens']:>13,} {row['unigram_bpb']:>11.4f} {row['bigram_bpb']:>10.4f}"
        )
    print()

    payload = base_result(
        "ch21_data",
        args.seed,
        {
            "corpus_path": args.corpus,
            "val_frac": args.val_frac,
            "max_train_tokens": args.max_train_tokens,
            "val_tokens": args.val_tokens,
            "fractions": list(FRACTIONS),
            "dup_repeats": list(DUP_REPEATS),
            "alpha": args.alpha,
        },
        "cpu",
    )
    payload.update(
        {
            "params": 0,
            "steps": 0,
            "tokens_seen": 0,
            "n_train_tokens": corpus.n_train,
            "n_val_tokens": corpus.n_val,
            "vocab_size": vocab,
            "bytes_per_token": round(corpus.bytes_per_token, 4),
            "rows": rows,
            "final": {
                "bigram_bpb_100pct": rows[3]["bigram_bpb"],
                "bigram_bpb_100pct_dup2": rows[4]["bigram_bpb"],
                "bigram_bpb_100pct_dup4": rows[5]["bigram_bpb"],
                "unigram_bpb_100pct": rows[3]["unigram_bpb"],
            },
            "samples": [],
        }
    )
    path = write_result("ch21_data", args.seed, payload, args.results_dir)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
