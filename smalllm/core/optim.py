"""Optimizers used from chapter 16 on: parameter groups, WSD, and Muon."""

import math

import torch


def newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Orthogonalize a 2D gradient with the Muon Newton-Schulz iteration."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x


class MuonAdamW(torch.optim.Optimizer):
    """Muon for 2D hidden matrices, AdamW for embeddings, head and 1D params.

    Muon (Jordan et al. 2024) takes the momentum-smoothed gradient, orthogonalizes
    it with Newton-Schulz, and steps with that. It is meant for the hidden weight
    matrices; the embedding table, the output head and every 1D parameter stay on
    AdamW.
    """

    def __init__(
        self,
        param_groups,
        betas=(0.9, 0.95),
        eps=1e-9,
        momentum: float = 0.95,
        nesterov: bool = True,
    ):
        defaults = dict(
            lr=1e-3,
            weight_decay=0.0,
            betas=betas,
            eps=eps,
            use_muon=False,
            momentum=momentum,
            nesterov=nesterov,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]

                if group["use_muon"]:
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = state["momentum_buffer"] = torch.zeros_like(p)
                    buf.mul_(group["momentum"]).add_(g)
                    update = buf
                    if group["nesterov"]:
                        update = g.add(buf, alpha=group["momentum"])
                    update = newton_schulz(update).to(p.dtype)
                    # scale the update for non-square matrices (Muon paper)
                    scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                    p.add_(update, alpha=-lr * scale)
                else:
                    b1, b2 = group["betas"]
                    m = state.get("exp_avg")
                    v = state.get("exp_avg_sq")
                    if m is None:
                        m = state["exp_avg"] = torch.zeros_like(p)
                        v = state["exp_avg_sq"] = torch.zeros_like(p)
                        state["step"] = 0
                    state["step"] += 1
                    t = state["step"]
                    m.mul_(b1).add_(g, alpha=1 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1 - b2)
                    step_size = lr / (1 - b1**t)
                    denom = (v.sqrt() / math.sqrt(1 - b2**t)).add_(group["eps"])
                    p.addcdiv_(m, denom, value=-step_size)

                if wd:
                    p.mul_(1 - lr * wd)


def _is_embedding_or_head(name: str) -> bool:
    return any(k in name for k in ("embed", "lm_head", "wte", "head"))


def build_optimizer(model, cfg):
    """AdamW by default; MuonAdamW plus param groups when the config asks."""
    if cfg.optimizer == "muon":
        muon, decay, no_decay = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and not _is_embedding_or_head(name):
                muon.append(p)
            elif p.ndim >= 2:
                decay.append(p)
            else:
                no_decay.append(p)
        groups = [
            {"params": muon, "lr": cfg.muon_lr, "weight_decay": cfg.weight_decay, "use_muon": True},
            {"params": decay, "lr": cfg.lr, "weight_decay": cfg.weight_decay, "use_muon": False},
            {"params": no_decay, "lr": cfg.lr, "weight_decay": 0.0, "use_muon": False},
        ]
        return MuonAdamW([g for g in groups if g["params"]])

    params = list(model.parameters())
    want_fused = cfg.fused_adamw and torch.cuda.is_available()
    if cfg.no_decay_1d:
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]
        groups = [
            {"params": decay, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "lr": cfg.lr, "weight_decay": 0.0},
        ]
        kwargs = {"fused": True} if want_fused else {}
        return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-9, **kwargs)

    kwargs = {"fused": True} if want_fused else {}
    try:
        return torch.optim.AdamW(
            params, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay,
            eps=1e-9, **kwargs,
        )
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(
            params, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay, eps=1e-9
        )


def wsd_lambda(total_steps: int, warmup_steps: int, decay_frac: float, min_ratio: float):
    """Warmup, stable at 1.0, then linear decay to min_ratio over the last decay_frac."""
    decay_steps = max(1, int(total_steps * decay_frac))
    stable_end = max(warmup_steps + 1, total_steps - decay_steps)

    def fn(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * step / max(1, warmup_steps)
        if step < stable_end:
            return 1.0
        remaining = max(0, total_steps - step)
        t = remaining / decay_steps
        return min_ratio + (1.0 - min_ratio) * min(1.0, t)

    return fn
