"""Stage 1: train a small CNN from scratch on clean Fashion-MNIST.

    uv run python train.py            # writes runs/base/
"""

import argparse
import json
import time

import torch

from firstmodelmetrics import config, data
from firstmodelmetrics.engine import evaluate, get_device, save_checkpoint, train_one_epoch
from firstmodelmetrics.model import SmallCNN, count_params


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--out", default="base", help="run name under runs/")
    args = p.parse_args()

    torch.manual_seed(config.SEED)
    device = get_device()
    splits = data.get_splits()
    x_train, y_train = splits["base_train"]
    x_val, y_val = splits["base_val"]

    model = SmallCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    gen = torch.Generator().manual_seed(config.SEED)

    print(f"Training on {device}: {len(x_train):,} clean images, {count_params(model):,} parameters")
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, x_train, y_train, optimizer, device, args.batch_size, gen)
        val_loss, val_acc = evaluate(model, x_val, y_val, device)
        scheduler.step()
        secs = time.perf_counter() - t0
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc, seconds=secs))
        print(f"epoch {epoch:2d}/{args.epochs}  train loss {train_loss:.4f} acc {train_acc:6.2%}"
              f"  |  val loss {val_loss:.4f} acc {val_acc:6.2%}  ({secs:.1f}s)")

    out = config.RUNS_DIR / args.out
    meta = {
        "stage": "train",
        "trained_on": "clean",
        "epochs": args.epochs,
        "lr": args.lr,
        "total_params": count_params(model),
        "trainable_params": count_params(model, trainable_only=True),
        "train_seconds": sum(h["seconds"] for h in history),
    }
    save_checkpoint(out / "model.pt", model, meta)
    (out / "history.json").write_text(json.dumps({"meta": meta, "epochs": history}, indent=2))
    print(f"Saved {out / 'model.pt'}")


if __name__ == "__main__":
    main()
