"""LLM stage 3: fine-tune a model on Shakespeare, fully or with LoRA.

  full  update every weight (strongest, largest checkpoint, most forgetting)
  lora  freeze the model; train small low-rank "adapter" matrices beside its layers
        (a few % of the parameters, a checkpoint of a few MB)

Every --eval-every steps it scores held-out Shakespeare (is it learning the new
domain?) and held-out stories (is it forgetting the old one?).

    uv run python llm/finetune.py --mode full                         # -> runs/llm/ft_full
    uv run python llm/finetune.py --mode lora                         # -> runs/llm/ft_lora
    uv run python llm/finetune.py --mode lora --from-run pretrained   # -> runs/llm/pretrained_lora
"""

import argparse
import json

import torch

from firstmodelmetrics.llm import config
from firstmodelmetrics.llm.data import eval_documents, load_shakespeare, token_stream
from firstmodelmetrics.llm.engine import get_device, train_lm
from firstmodelmetrics.llm.evaluate import EvalSet, score
from firstmodelmetrics.llm.modeling import count_params, load_model, read_meta

DEFAULT_LR = {("base", "full"): 3e-4, ("base", "lora"): 2e-3,
              ("pretrained", "full"): 5e-5, ("pretrained", "lora"): 5e-4}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["full", "lora"], required=True)
    p.add_argument("--from-run", default="base", help="'base' (tiny model), 'pretrained' (SmolLM2) or any run")
    p.add_argument("--out", help="run name to write (default: ft_<mode> for base, <from-run>_<mode> otherwise)")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, help="default depends on model and mode")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=30)
    p.add_argument("--lora-rank", type=int, default=8)
    args = p.parse_args()
    out_name = args.out or (f"ft_{args.mode}" if args.from_run == "base" else f"{args.from_run}_{args.mode}")
    lr = args.lr or DEFAULT_LR.get((args.from_run, args.mode), 2e-3 if args.mode == "lora" else 1e-4)

    torch.manual_seed(config.SEED)
    device = get_device()
    model, tokenizer = load_model(args.from_run, device)
    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora = LoraConfig(r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.05,
                          target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
        model = get_peft_model(model, lora)

    train_text, _ = load_shakespeare()
    stream = token_stream(tokenizer, [train_text])
    eval_sets = {name: EvalSet(tokenizer, docs) for name, docs in eval_documents(quick=True).items()}

    def evaluate():
        row = {}
        for name, eval_set in eval_sets.items():
            m = score(model, eval_set, device)
            row[f"{name}_loss"], row[f"{name}_bpb"] = m["loss"], m["bits_per_byte"]
        return row

    n_trainable, n_total = count_params(model, trainable_only=True), count_params(model)
    print(f"Fine-tuning '{args.from_run}' ({args.mode}) on {device}: {len(stream):,} tokens of Shakespeare, "
          f"{n_trainable:,} of {n_total:,} parameters trainable ({n_trainable / n_total:.1%}), lr {lr}")
    history = train_lm(model, stream, device=device, steps=args.steps, lr=lr, batch_size=args.batch_size,
                       context=config.CONTEXT, eval_every=args.eval_every, evaluate=evaluate,
                       weight_decay=0.0 if args.mode == "lora" else 0.01, seed=config.SEED)

    out = config.RUNS / out_name
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)  # for LoRA this writes only the adapter
    tokenizer.save_pretrained(out)
    meta = {
        "stage": "finetune",
        "mode": args.mode,
        "from_run": args.from_run,
        "base_meta": read_meta(args.from_run),
        "trained_on": "stories, then Shakespeare" if args.from_run == "base" else "Shakespeare",
        "steps": args.steps,
        "lr": lr,
        "batch_size": args.batch_size,
        "lora_rank": args.lora_rank if args.mode == "lora" else None,
        "finetune_tokens": len(stream),
        "total_params": n_total,
        "trainable_params": n_trainable,
        "train_seconds": history[-1]["seconds"],
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "history.json").write_text(json.dumps({"meta": meta, "steps": history}, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
