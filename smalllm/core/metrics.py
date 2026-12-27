"""Bits per byte, the tokenizer-invariant quality metric used everywhere.

BPB = (cross entropy in nats / ln 2) / bytes per token.

Plain loss depends on how the tokenizer splits text, so it cannot compare a
50k BPE model against an 8k BPE model. Bits per byte can.
"""

import math

LN2 = math.log(2)


def bpb_from_nats(nats_per_token: float, bytes_per_token: float) -> float:
    return (nats_per_token / LN2) / bytes_per_token


def uniform_bpb(vocab_size: int, bytes_per_token: float) -> float:
    """BPB of a model that spreads probability evenly over the vocabulary."""
    return (math.log(vocab_size) / LN2) / bytes_per_token
