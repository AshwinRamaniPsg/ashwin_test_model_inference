"""LLM stage 1: train a tiny language model from scratch on children's stories.

Trains a tokenizer (4,096 text pieces) and a 12M-parameter Llama-style model
to predict the next token of ~47,000 short stories.

    uv run python llm/train.py               # about 8 minutes on an Apple M5
    uv run python llm/train.py --steps 300   # a quick 1-minute version
"""

import argparse
import json

import torch

from firstmodelmetrics.llm import config
from firstmodelmetrics.llm.data import eval_documents, load_stories, token_stream
from firstmodelmetrics.llm.engine import get_device, train_lm
from firstmodelmetrics.llm.evaluate import EvalSet, generate, score
from firstmodelmetrics.llm.modeling import build_tiny_model, count_params, train_tokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--out", default="base", help="run name under runs/llm/")
    args = p.parse_args()

    torch.manual_seed(config.SEED)
    device = get_device()
    train_stories, _ = load_stories()

    print(f"Training a tokenizer on {len(train_stories):,} stories ...")
    tokenizer = train_tokenizer(train_stories)
    stream = token_stream(tokenizer, train_stories)
    model = build_tiny_model(tokenizer).to(device)
    tokens_seen = args.steps * args.batch_size * config.CONTEXT
    print(f"Training on {device}: {count_params(model):,} parameters, {len(stream):,} tokens of stories, "
          f"{args.steps} steps x {args.batch_size * config.CONTEXT:,} tokens "
          f"= {tokens_seen / len(stream):.1f} passes over the data")

    eval_set = EvalSet(tokenizer, eval_documents(quick=True)["stories"])

    def evaluate():
        m = score(model, eval_set, device)
        return {"stories_loss": m["loss"], "stories_bpb": m["bits_per_byte"]}

    history = train_lm(model, stream, device=device, steps=args.steps, lr=args.lr, batch_size=args.batch_size,
                       context=config.CONTEXT, eval_every=args.eval_every, evaluate=evaluate, seed=config.SEED)

    out = config.RUNS / args.out
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    meta = {
        "stage": "train",
        "trained_on": "stories",
        "steps": args.steps,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "context": config.CONTEXT,
        "train_tokens": len(stream),
        "tokens_seen": tokens_seen,
        "total_params": count_params(model),
        "trainable_params": count_params(model, trainable_only=True),
        "train_seconds": history[-1]["seconds"],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "history.json").write_text(json.dumps({"meta": meta, "steps": history}, indent=2))
    print(f"Saved {out}")

    sample = generate(model, tokenizer, device, prompts=config.PROMPTS[:1])[0]
    print(f"\nSample:\n{sample['prompt']}{sample['completion']}")


if __name__ == "__main__":
    main()
