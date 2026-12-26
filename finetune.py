"""Stage 3: fine-tune the trained model on a small set of shifted images.

Two strategies:
  head  freeze the backbone, retrain only the final layer (cheap, limited)
  full  retrain every layer at a lower learning rate (stronger, may forget)

Each epoch it measures accuracy on the shifted validation set (is it learning
the new domain?) and the clean validation set (is it forgetting the old one?).

    uv run python finetune.py --mode head --out ft_head
    uv run python finetune.py --mode full --out ft_full
"""

import argparse
import json
import time

import torch

from firstmodelmetrics import config, data
from firstmodelmetrics.engine import evaluate, get_device, load_checkpoint, save_checkpoint, train_one_epoch
from firstmodelmetrics.model import count_params

DEFAULT_LR = {"head": 1e-2, "full": 5e-4}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["head", "full"], required=True)
    p.add_argument("--from-run", default="base", help="run to start from")
    p.add_argument("--out", help="run name to write (default: ft_<mode>)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, help="default: 1e-2 for head, 5e-4 for full")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    out = config.RUNS_DIR / (args.out or f"ft_{args.mode}")
    lr = args.lr or DEFAULT_LR[args.mode]

    torch.manual_seed(config.SEED)
    device = get_device()
    splits = data.get_splits()
    x_train, y_train = splits["ft_train"]
    x_shift_val, y_shift_val = splits["ft_val"]
    x_clean_val, y_clean_val = splits["base_val"]

    model, base_meta = load_checkpoint(config.RUNS_DIR / args.from_run / "model.pt", device)
    if args.mode == "head":
        for param in model.backbone.parameters():
            param.requires_grad = False
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    gen = torch.Generator().manual_seed(config.SEED)

    def measure(epoch, train_loss=None, train_acc=None, secs=0.0):
        _, shifted = evaluate(model, x_shift_val, y_shift_val, device)
        _, clean = evaluate(model, x_clean_val, y_clean_val, device)
        print(f"epoch {epoch:2d}/{args.epochs}  shifted val acc {shifted:6.2%}  |  clean val acc {clean:6.2%}"
              + (f"  (train loss {train_loss:.4f}, {secs:.1f}s)" if train_loss is not None else "  (before fine-tuning)"))
        return dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                    shifted_val_acc=shifted, clean_val_acc=clean, seconds=secs)

    n_trainable = count_params(model, trainable_only=True)
    print(f"Fine-tuning ({args.mode}) on {device}: {len(x_train):,} shifted images, "
          f"{n_trainable:,} of {count_params(model):,} parameters trainable, lr {lr}")
    history = [measure(0)]
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, x_train, y_train, optimizer, device, args.batch_size,
                                                gen, frozen_backbone=args.mode == "head")
        scheduler.step()
        history.append(measure(epoch, train_loss, train_acc, time.perf_counter() - t0))

    meta = {
        "stage": "finetune",
        "mode": args.mode,
        "from_run": args.from_run,
        "trained_on": "clean, then shifted",
        "epochs": args.epochs,
        "lr": lr,
        "finetune_images": len(x_train),
        "total_params": count_params(model),
        "trainable_params": n_trainable,
        "train_seconds": sum(h["seconds"] for h in history),
        "base_train_seconds": base_meta.get("train_seconds"),
    }
    save_checkpoint(out / "model.pt", model, meta)
    (out / "history.json").write_text(json.dumps({"meta": meta, "epochs": history}, indent=2))
    print(f"Saved {out / 'model.pt'}")


if __name__ == "__main__":
    main()
