"""Save and load model weights so inference chapters can reuse a trained model."""

import os

import torch


def unwrap(model):
    """torch.compile wraps the module; the original is under _orig_mod."""
    return getattr(model, "_orig_mod", model)


def save_checkpoint(model, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(unwrap(model).state_dict(), path)
    return path


def load_checkpoint(model, path: str, device):
    state = torch.load(path, map_location=device)
    unwrap(model).load_state_dict(state)
    model.to(device)
    return model
