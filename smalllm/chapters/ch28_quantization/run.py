"""Chapter 28: weight-only quantization of the chapter 04 baseline.

    python -m smalllm.chapters.ch28_quantization.run --corpus data/tinystories_valid.txt \
        [--checkpoint path.pt]

Builds the default chapter 04 model, loads a float32 checkpoint when one is
given (otherwise keeps the random initialization and says so), measures val
BPB, then quantizes the layers inside the blocks at 8 bits and at 4 bits and
measures val BPB again. Prints a small table of weight bytes and val BPB for
each variant and writes results/ch28_quantization_seed1337.json.
"""

import argparse
import copy
import time

import torch
import torch.nn as nn

from smalllm.chapters.ch28_quantization.model import (
    Config,
    QuantizedLinear,
    build_model,
    quantize_model,
)
from smalllm.core.checkpoint import load_checkpoint
from smalllm.core.data import Corpus
from smalllm.core.evaluate import eval_bpb
from smalllm.core.metrics import uniform_bpb
from smalllm.core.results import base_result, write_result
from smalllm.core.tokenizer import Tokenizer


def weight_bytes(model: nn.Module) -> int:
    """Bytes to store all model weights.

    Float32 parameters (embeddings, head, LayerNorm, biases) count 4 bytes per
    element. Quantized weights count bits/8 bytes per element (1 byte for int8,
    0.5 bytes for int4) and each per-row scale counts 4 float32 bytes.
    """
    total_bits = 0
    for module in model.modules():
        if isinstance(module, QuantizedLinear):
            total_bits += module.qweight.numel() * module.bits
            total_bits += module.scale.numel() * 32
        for param in module.parameters(recurse=False):
            total_bits += param.numel() * param.element_size() * 8
    return total_bits // 8


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def main():
    parser = argparse.ArgumentParser(description="Chapter 28: weight-only quantization")
    parser.add_argument("--corpus", default="data/tinystories_valid.txt")
    parser.add_argument("--checkpoint", default=None, help="float32 state dict from a ch04-style run")
    parser.add_argument("--val-frac", type=float, default=Config.val_frac)
    parser.add_argument("--eval-chunks", type=int, default=Config.eval_chunks)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=Config.seed)
    args = parser.parse_args()

    t0 = time.time()
    device = resolve_device(args.device)
    tokenizer = Tokenizer()
    corpus = Corpus(args.corpus, tokenizer, args.val_frac)
    vocab = tokenizer.vocab_size

    torch.manual_seed(args.seed)
    cfg = Config()
    model = build_model(cfg).to(device)
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, device)
        source = args.checkpoint
    else:
        source = "random weights (no checkpoint); BPB sits near uniform"
    n_params = sum(p.numel() for p in model.parameters())

    print(f"corpus            {args.corpus}")
    print(f"checkpoint        {source}")
    print(f"params            {n_params:,}")
    print(f"val tokens        {corpus.n_val:,}")
    print(f"bytes per token   {corpus.bytes_per_token:.4f}")
    print(f"uniform BPB       {uniform_bpb(vocab, corpus.bytes_per_token):.4f}")
    print()

    def evaluate(m):
        return eval_bpb(
            m,
            corpus.val,
            cfg.context_size,
            corpus.bytes_per_token,
            device,
            vocab,
            args.eval_chunks,
            batch_size=cfg.batch_size,
        )

    variants = {}
    fp32_eval = evaluate(model)
    variants["fp32"] = {"bits": 32, "quantized": False, "weight_bytes": weight_bytes(model), "eval": fp32_eval}

    for bits in (8, 4):
        name = f"int{bits}"
        qmodel = quantize_model(copy.deepcopy(model), bits).to(device)
        q_eval = evaluate(qmodel)
        variants[name] = {"bits": bits, "quantized": True, "weight_bytes": weight_bytes(qmodel), "eval": q_eval}
        del qmodel

    print(f"{'variant':<8} {'weight bytes':>14} {'val BPB':>10}")
    for name in ("fp32", "int8", "int4"):
        v = variants[name]
        print(f"{name:<8} {v['weight_bytes']:>14,} {v['eval']['bpb']:>10.4f}")
    print()

    wall = time.time() - t0

    payload = base_result(
        "ch28_quantization",
        args.seed,
        {
            "corpus_path": args.corpus,
            "val_frac": args.val_frac,
            "checkpoint": args.checkpoint,
            "bits": [8, 4],
            "n_layer": cfg.n_layer,
            "n_embd": cfg.n_embd,
            "n_head": cfg.n_head,
            "context_size": cfg.context_size,
        },
        str(device),
    )
    payload.update(
        {
            "params": n_params,
            "steps": 0,
            "tokens_seen": 0,
            "n_train_tokens": corpus.n_train,
            "n_val_tokens": corpus.n_val,
            "val_bytes": corpus.val_bytes,
            "bytes_per_token": round(corpus.bytes_per_token, 4),
            "vocab_size": vocab,
            "uniform_bpb": round(uniform_bpb(vocab, corpus.bytes_per_token), 4),
            "checkpoint_loaded": bool(args.checkpoint),
            "variants": {
                name: {
                    "bits": v["bits"],
                    "quantized": v["quantized"],
                    "weight_bytes": v["weight_bytes"],
                    "val_bpb": round(v["eval"]["bpb"], 5),
                    "val_nats": round(v["eval"]["nats_per_token"], 5),
                    "perplexity": round(v["eval"]["perplexity"], 3),
                    "chunks": v["eval"]["chunks"],
                    "tokens": v["eval"]["tokens"],
                }
                for name, v in variants.items()
            },
            "final": {
                "fp32_val_bpb": round(variants["fp32"]["eval"]["bpb"], 5),
                "int8_val_bpb": round(variants["int8"]["eval"]["bpb"], 5),
                "int4_val_bpb": round(variants["int4"]["eval"]["bpb"], 5),
            },
            "wall_time_s": round(wall, 1),
            "samples": [],
        }
    )
    path = write_result("ch28_quantization", args.seed, payload, args.results_dir)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
