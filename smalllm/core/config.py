"""Training and evaluation settings shared by every chapter.

A chapter's model config subclasses TrainConfig and adds its own model
fields, so one object drives the whole harness.
"""

from dataclasses import asdict, dataclass


@dataclass
class TrainConfig:
    # data
    corpus_path: str = "data/tinystories_valid.txt"
    val_frac: float = 0.05
    cache_dir: str = "data/cache"
    tokenizer_path: str = ""

    # training budget
    batch_size: int = 16
    budget_tokens: int = 20_000_000
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_chunks: int = 64

    # training mechanics (chapters 16 to 19 change these)
    optimizer: str = "adamw"
    muon_lr: float = 0.02
    no_decay_1d: bool = False
    fused_adamw: bool = False
    schedule: str = "cosine"
    wsd_decay_frac: float = 0.2
    grad_accum: int = 1
    compile: bool = False

    # run setup
    seed: int = 1337
    device: str = "auto"
    results_dir: str = "results"
    sample_tokens: int = 100
    sample_temperature: float = 0.8
    sample_prompts: tuple = (
        "Once upon a time",
        "The little dog",
        "One day, Lily",
    )

    def to_dict(self) -> dict:
        return asdict(self)
