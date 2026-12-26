"""Training loop, prediction, checkpoints and timing: shared by every stage."""

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import batches
from .model import SmallCNN


def get_device() -> torch.device:
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _sync(device: torch.device) -> None:
    """GPU work is asynchronous; wait for it before reading a clock."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def train_one_epoch(model, x, y, optimizer, device, batch_size, generator, frozen_backbone=False):
    model.train()
    if frozen_backbone:
        # Keep BatchNorm statistics fixed too, or the "frozen" features still drift.
        model.backbone.eval()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    for xb, yb in batches(x, y, batch_size, shuffle=True, generator=generator):
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * len(xb)
        correct += (logits.argmax(1) == yb).sum()
    n = len(x)
    return total_loss.item() / n, correct.item() / n


@torch.no_grad()
def predict(model, x, device, batch_size=1024) -> torch.Tensor:
    """Run inference; return raw logits on the CPU."""
    model.eval()
    out = [model(x[i : i + batch_size].to(device)).float().cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(out)


def evaluate(model, x, y, device) -> tuple[float, float]:
    logits = predict(model, x, device)
    return F.cross_entropy(logits, y).item(), (logits.argmax(1) == y).float().mean().item()


@torch.no_grad()
def benchmark(model, device, batch_size=256, iters=50, single_runs=200) -> dict:
    """Inference speed: batched throughput and single-image latency."""
    model.eval()
    x = torch.rand(batch_size, 1, 28, 28, device=device)
    for _ in range(10):
        model(x)
    _sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        model(x)
    _sync(device)
    per_batch = (time.perf_counter() - start) / iters

    one = x[:1]
    for _ in range(10):
        model(one)
    _sync(device)
    times = []
    for _ in range(single_runs):
        t0 = time.perf_counter()
        model(one)
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "device": str(device),
        "batch_size": batch_size,
        "throughput_images_per_sec": batch_size / per_batch,
        "single_image_latency_ms_p50": times[len(times) // 2],
        "single_image_latency_ms_p95": times[int(len(times) * 0.95)],
    }


def save_checkpoint(path: Path, model, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_checkpoint(path: Path, device) -> tuple[SmallCNN, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = SmallCNN()
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt["meta"]
