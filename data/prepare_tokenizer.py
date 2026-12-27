"""Train a small byte-level BPE tokenizer on the corpus (chapter 13).

    python data/prepare_tokenizer.py --vocab-size 8192 --out data/tokenizer_8k.json

Uses the HuggingFace `tokenizers` library (Rust) so training 8k merges takes
seconds instead of minutes of pure Python. The output is a single JSON file
that smalllm.core.tokenizer.Tokenizer loads when a config sets tokenizer_path.
"""

import argparse
import os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/tinystories_valid.txt")
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--out", default="data/tokenizer_8k.json")
    args = parser.parse_args()

    if os.path.exists(args.out):
        print(f"{args.out} already exists")
        return

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    def lines():
        with open(args.corpus, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield line

    tok.train_from_iterator(lines(), trainer)
    tok.save(args.out)
    print(f"wrote {args.out} with vocab {tok.get_vocab_size():,} from {args.corpus}")


if __name__ == "__main__":
    main()
