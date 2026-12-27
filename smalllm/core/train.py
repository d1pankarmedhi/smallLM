"""The shared training loop and CLI.

    python -m smalllm.core.train --chapter ch04_transformer --seed 1337

A chapter supplies `smalllm/chapters/<name>/model.py` with a `Config`
dataclass (subclassing TrainConfig) and `build_model(config)`. Everything
else, from the seed to the results JSON, is identical across chapters so that
a measured difference belongs to the model.
"""

import argparse
import dataclasses
import importlib
import json
import os
import platform
import time

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from smalllm.core.config import TrainConfig
from smalllm.core.data import Batcher, Corpus
from smalllm.core.evaluate import eval_bpb
from smalllm.core.generate import generate
from smalllm.core.checkpoint import save_checkpoint
from smalllm.core.metrics import uniform_bpb
from smalllm.core.optim import build_optimizer, wsd_lambda
from smalllm.core.tokenizer import Tokenizer


def load_chapter(name: str):
    mod = importlib.import_module(f"smalllm.chapters.{name}.model")
    return mod.Config(), mod.build_model


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return f"cpu ({platform.processor() or platform.machine()})"


def build_scheduler(optimizer, cfg: TrainConfig, total_steps: int):
    warmup = min(cfg.warmup_steps, max(1, total_steps // 4))
    if cfg.schedule == "wsd":
        min_ratio = cfg.min_lr / cfg.lr
        fn = wsd_lambda(total_steps, warmup, cfg.wsd_decay_frac, min_ratio)
        return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)
    decay_steps = max(1, total_steps - warmup)
    warm = LinearLR(optimizer, start_factor=0.1, total_iters=warmup)
    decay = CosineAnnealingLR(optimizer, T_max=decay_steps, eta_min=cfg.min_lr)
    return SequentialLR(optimizer, schedulers=[warm, decay], milestones=[warmup])


def apply_overrides(cfg, sets: list[str]):
    for item in sets:
        key, _, value = item.partition("=")
        if not hasattr(cfg, key):
            raise SystemExit(f"unknown config field: {key}")
        current = getattr(cfg, key)
        if isinstance(current, bool):
            new = value.lower() in {"1", "true", "yes"}
        elif isinstance(current, int):
            new = int(value)
        elif isinstance(current, float):
            new = float(value)
        else:
            new = value
        setattr(cfg, key, new)
    return cfg


def train(
    chapter: str,
    cfg: TrainConfig,
    build_model,
    run_dir: str | None = None,
    log=print,
) -> dict:
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = pick_device(cfg.device)
    tokenizer = Tokenizer(tokenizer_path=cfg.tokenizer_path or None)
    vocab_size = getattr(cfg, "vocab_size", tokenizer.vocab_size)
    context_size = cfg.context_size

    corpus = Corpus(cfg.corpus_path, tokenizer, cfg.val_frac, cfg.cache_dir)
    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    tokens_per_step = cfg.batch_size * context_size * cfg.grad_accum
    steps = max(1, cfg.budget_tokens // tokens_per_step)
    batcher = Batcher(corpus.train, context_size, cfg.batch_size, seed=cfg.seed)

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps)
    if cfg.compile:
        model = torch.compile(model)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    amp_dtype = torch.float16 if use_amp else torch.float32

    log(
        f"{chapter} | seed {cfg.seed} | {n_params:,} params | {corpus.n_train:,} train tokens | "
        f"{corpus.n_val:,} val tokens | {steps} steps | {describe_device(device)}"
    )

    history = []
    model.train()
    t0 = time.time()
    peak_mb = 0.0
    for step in range(steps):
        for _ in range(cfg.grad_accum):
            x, y = batcher.next(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, y)
            scaler.scale(loss / cfg.grad_accum).backward()

        if use_amp:
            # Gradients are scaled; unscale before clipping so the threshold
            # means what the config says.
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        if use_amp:
            peak_mb = max(peak_mb, torch.cuda.max_memory_allocated() / 2**20)

        if (step + 1) % cfg.eval_every == 0 or step == steps - 1:
            ev = eval_bpb(
                model,
                corpus.val,
                context_size,
                corpus.bytes_per_token,
                device,
                vocab_size,
                cfg.eval_chunks,
                batch_size=cfg.batch_size,
            )
            record = {
                "step": step + 1,
                "train_loss": round(loss.item(), 5),
                "val_bpb": round(ev["bpb"], 5),
                "val_nats": round(ev["nats_per_token"], 5),
                "perplexity": round(ev["perplexity"], 3),
            }
            history.append(record)
            log(
                f"  step {record['step']:5d} | train loss {record['train_loss']:.4f} | "
                f"val bpb {record['val_bpb']:.4f} | ppl {record['perplexity']:.1f} | "
                f"lr {scheduler.get_last_lr()[0]:.2e}"
            )
            model.train()

    wall = time.time() - t0
    final = history[-1]

    # Fixed-seed samples so two chapters can be compared qualitatively.
    samples = []
    model.eval()
    sample_generator_state = torch.random.get_rng_state()
    torch.manual_seed(cfg.seed)
    for prompt in cfg.sample_prompts:
        ids = torch.tensor([tokenizer.encode(prompt)], device=device)
        out = generate(
            model,
            ids,
            context_size,
            cfg.sample_tokens,
            temperature=cfg.sample_temperature,
            eos_id=tokenizer.eot_id,
        )
        samples.append({"prompt": prompt, "text": tokenizer.decode(out[0].tolist())})
    torch.random.set_rng_state(sample_generator_state)

    result = {
        "chapter": chapter,
        "seed": cfg.seed,
        "params": n_params,
        "steps": steps,
        "tokens_seen": steps * tokens_per_step,
        "eval": history,
        "final": {
            "val_bpb": final["val_bpb"],
            "perplexity": final["perplexity"],
            "val_nats": final["val_nats"],
        },
        "uniform_bpb": round(uniform_bpb(vocab_size, corpus.bytes_per_token), 4),
        "bytes_per_token": round(corpus.bytes_per_token, 4),
        "wall_time_s": round(wall, 2),
        "train_tokens_per_s": round(steps * tokens_per_step / wall, 1),
        "peak_memory_mb": round(peak_mb, 1) if use_amp else None,
        "device": describe_device(device),
        "config": cfg.to_dict(),
        "samples": samples,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    run_dir = run_dir or cfg.results_dir
    os.makedirs(run_dir, exist_ok=True)
    out_path = os.path.join(run_dir, f"{chapter}_seed{cfg.seed}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    save_checkpoint(model, os.path.join(run_dir, f"{chapter}_seed{cfg.seed}.pt"))
    log(f"wrote {out_path}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Train one chapter of smallLM 101")
    parser.add_argument("--chapter", required=True, help="chapter folder name, e.g. ch04_transformer")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--corpus", default=None, help="override corpus_path")
    parser.add_argument("--budget-tokens", type=int, default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override any config field, repeatable")
    args = parser.parse_args()

    cfg, build_model = load_chapter(args.chapter)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.device is not None:
        cfg.device = args.device
    if args.corpus is not None:
        cfg.corpus_path = args.corpus
    if args.budget_tokens is not None:
        cfg.budget_tokens = args.budget_tokens
    if args.results_dir is not None:
        cfg.results_dir = args.results_dir
    apply_overrides(cfg, args.set)

    train(args.chapter, cfg, build_model)


if __name__ == "__main__":
    main()
