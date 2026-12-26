"""The training loop used both for training from scratch and for fine-tuning."""

import math
import time

import torch
import torch.nn.functional as F

from .data import sample_batch


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _lr_lambda(warmup, total, min_ratio=0.1):
    """Linear warm-up, then cosine decay to min_ratio of the peak learning rate."""
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return f


def train_lm(model, stream, *, device, steps, lr, batch_size, context, eval_every, evaluate,
             warmup=None, weight_decay=0.1, seed=0, log=print):
    """Next-token prediction on random windows of `stream`.

    `evaluate()` returns a dict of metrics; it runs before training and every `eval_every` steps.
    Returns the history: one row per evaluation.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    warmup = warmup if warmup is not None else max(1, steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda(warmup, steps))
    gen = torch.Generator().manual_seed(seed)
    use_bf16 = device.type in ("mps", "cuda")  # half-precision math: ~1.5x faster on Apple GPUs

    history = [{"step": 0, "train_loss": None, "seconds": 0.0, **evaluate()}]
    log(_fmt(history[-1]))
    model.train()
    running, n_running = torch.zeros((), device=device), 0
    start = time.perf_counter()
    for step in range(1, steps + 1):
        x = sample_batch(stream, batch_size, context, gen).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids=x[:, :-1]).logits
        loss = F.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        running += loss.detach()
        n_running += 1
        if step % eval_every == 0 or step == steps:
            row = {"step": step, "train_loss": (running / n_running).item(),
                   "seconds": time.perf_counter() - start, **evaluate()}
            history.append(row)
            log(_fmt(row, steps))
            running.zero_()
            n_running = 0
    return history


def _fmt(row, steps=None):
    parts = [f"step {row['step']:5d}" + (f"/{steps}" if steps else "")]
    if row["train_loss"] is not None:
        parts.append(f"train loss {row['train_loss']:.3f}")
    for k, v in row.items():
        if k.endswith("_loss") and k != "train_loss":
            parts.append(f"{k.removesuffix('_loss')} loss {v:.3f}")
        elif k.endswith("_bpb"):
            parts.append(f"{k.removesuffix('_bpb')} bits/byte {v:.3f}")
    if row["seconds"]:
        parts.append(f"{row['seconds']:.0f}s")
    return "  ".join(parts)
