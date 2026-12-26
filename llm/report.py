"""LLM stage 5: compare every run; write reports/llm/report.md and its charts.

    uv run python llm/report.py
"""

import argparse
import json
from datetime import date

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from firstmodelmetrics.charts import (
    DPI, INK, INK_2, PALETTE, PX, REF_LINE, LINE_W, from_top, header, line, plt, px_to_data, rounded_column,
)
from firstmodelmetrics.llm import config

FAMILIES = [
    ("Tiny model, trained here (12M)", {"before": "base", "full": "ft_full", "lora": "ft_lora"}),
    ("SmolLM2-135M, pretrained", {"before": "pretrained", "full": "pretrained_full", "lora": "pretrained_lora"}),
]
ROLES = {"before": ("Before fine-tuning", PALETTE[0]),
         "full": ("Full fine-tune", PALETTE[1]),
         "lora": ("LoRA fine-tune", PALETTE[2])}
DOMAINS = [("stories", "Stories (old domain)"), ("shakespeare", "Shakespeare (new domain)")]


def label(run):
    return config.LABELS.get(run, run)


def present_families(available):
    """[(family title, {role: run})] for families whose baseline has results."""
    out = []
    for title, roles in FAMILIES:
        found = {role: run for role, run in roles.items() if run in available}
        if "before" in found:
            out.append((title, found))
    return out


def chart_bpb(R, families, path):
    n = len(families)
    fig, axes = plt.subplots(1, n, figsize=(3.7 * n + 0.6, 3.9), dpi=DPI, sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.08 if n > 1 else 0.13, right=0.98, top=0.7, bottom=0.11, wspace=0.12)
    top = max(R[r][d]["bits_per_byte"] for _, roles in families for r in roles.values() for d, _ in DOMAINS)
    for ax, (title, roles) in zip(axes, families):
        ax.set_xlim(-0.5, len(DOMAINS) - 0.5)
        ax.set_ylim(0, top * 1.15)
    for ax, (title, roles) in zip(axes, families):
        dx, _ = px_to_data(ax)
        width, gap = 24 * PX * dx, 14 * PX * dx
        order = [role for role in ROLES if role in roles]
        total = len(order) * width + (len(order) - 1) * gap
        for gi, (domain, _) in enumerate(DOMAINS):
            for ri, role in enumerate(order):
                left = gi - total / 2 + ri * (width + gap)
                value = R[roles[role]][domain]["bits_per_byte"]
                rounded_column(ax, left, width, value, ROLES[role][1])
                ax.text(left + width / 2, value + top * 0.02, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(DOMAINS)), [name.replace(" (", "\n(") for _, name in DOMAINS], color=INK)
        ax.set_title(title, loc="left", fontsize=8.5, pad=8)
    used = [role for role in ROLES if any(role in roles for _, roles in families)]
    header(fig, "Bits per byte by model and domain",
           "Lower is better: bits needed per character of held-out text (comparable across tokenizers)",
           left=0.08 if n > 1 else 0.13)
    fig.legend(handles=[Patch(facecolor=ROLES[r][1], label=ROLES[r][0]) for r in used], loc="upper left",
               bbox_to_anchor=(0.075 if n > 1 else 0.125, 0.86), ncol=len(used), handlelength=1, handleheight=1)
    fig.savefig(path)
    plt.close(fig)


def chart_finetune_curves(H, families, path):
    rows = [(title, {role: run for role, run in roles.items() if role != "before" and run in H})
            for title, roles in families]
    rows = [(t, r) for t, r in rows if r]
    if not rows:
        return False
    cols = [DOMAINS[1], DOMAINS[0]]  # new domain first
    # Layout in inches: header 1.05in, x-axis 0.55in, 0.6in between rows.
    height = 2.4 * len(rows) + 1.6
    axes_h = (height - 1.6 - 0.6 * (len(rows) - 1)) / len(rows)
    fig, axes = plt.subplots(len(rows), 2, figsize=(7.4, height), dpi=DPI, sharey="row", squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.97, top=from_top(fig, 1.05), bottom=0.55 / height,
                        wspace=0.12, hspace=0.6 / axes_h)
    for r, (family, runs) in enumerate(rows):
        top = max(h[f"{d}_bpb"] for run in runs.values() for h in H[run]["steps"] for d, _ in DOMAINS)
        max_step = max(h["step"] for run in runs.values() for h in H[run]["steps"])
        for c, (domain, dname) in enumerate(cols):
            ax = axes[r][c]
            before = next(iter(H[run] for run in runs.values()))["steps"][0][f"{domain}_bpb"]
            ax.axhline(before, **REF_LINE)
            ends = []
            for role, run in runs.items():
                steps = [h["step"] for h in H[run]["steps"]]
                vals = [h[f"{domain}_bpb"] for h in H[run]["steps"]]
                line(ax, steps, vals, ROLES[role][1])
                ends.append((steps[-1], vals[-1]))
            # Put the reference label on the side of the dashed line away from where the lines end.
            above = all(y < before for _, y in ends)
            ax.text(max_step * 1.2, before + (0.02 if above else -0.03) * top, f"Before fine-tuning {before:.2f}",
                    ha="right", va="bottom" if above else "top", color=INK_2, fontsize=7)
            ys = sorted(y for _, y in ends)
            if all(b - a >= top * 0.06 for a, b in zip(ys, ys[1:])):
                for x, y in ends:
                    ax.text(x + max_step * 0.03, y, f"{y:.2f}", va="center", fontsize=7.5)
            ax.set_xlim(-max_step * 0.02, max_step * 1.22)
            ax.set_xticks(range(0, max_step + 1, max(1, max_step // 6)))
            ax.set_ylim(0, top * 1.12)
            ax.set_title(f"{family}: {dname}", loc="left", fontsize=8, pad=6)
            if r == len(rows) - 1:
                ax.set_xlabel("Fine-tuning step")
    header(fig, "Fine-tuning: learning Shakespeare vs forgetting stories",
           "Bits per byte on held-out text, measured during fine-tuning (lower is better)")
    used = [role for role in ("full", "lora") if any(role in runs for _, runs in rows)]
    fig.legend(handles=[Line2D([], [], color=ROLES[r][1], lw=LINE_W, label=ROLES[r][0]) for r in used],
               loc="upper left", bbox_to_anchor=(0.075, from_top(fig, 0.55)), ncol=len(used),
               handlelength=1.8)
    fig.savefig(path)
    plt.close(fig)
    return True


def chart_base_training(history, path):
    rows = history["steps"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=DPI)
    fig.subplots_adjust(left=0.1, right=0.95, top=0.72, bottom=0.15)
    train = [(h["step"], h["train_loss"]) for h in rows if h["train_loss"] is not None]
    val = [(h["step"], h["stories_loss"]) for h in rows]
    line(ax, *zip(*train), PALETTE[0])
    line(ax, *zip(*val), PALETTE[1])
    ax.set_xlabel("Training step")
    ax.set_ylim(0, max(v for _, v in val) * 1.05)
    header(fig, "Tiny model training", f"Loss per token (lower is better), {rows[-1]['step']:,} steps on stories",
           left=0.1)
    fig.legend(handles=[Line2D([], [], color=PALETTE[0], lw=LINE_W, label="Training batches"),
                        Line2D([], [], color=PALETTE[1], lw=LINE_W, label="Held-out stories")],
               loc="upper left", bbox_to_anchor=(0.095, 0.86), ncol=2, handlelength=1.8)
    fig.savefig(path)
    plt.close(fig)


def change(before, after):
    return f"{before:.2f} → {after:.2f} ({(after - before) / before:+.0%})"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", help="default: every run with results, the standard ones first")
    args = p.parse_args()

    if args.runs:
        candidates = args.runs
    else:
        found = sorted(d.name for d in config.RUNS.glob("*") if (d / "inference.json").exists())
        candidates = [r for r in config.LABELS if r in found] + [r for r in found if r not in config.LABELS]
    runs = [r for r in candidates if (config.RUNS / r / "inference.json").exists()]
    if not runs:
        raise SystemExit("No inference results yet: run llm/infer.py first (see README).")
    R = {r: json.loads((config.RUNS / r / "inference.json").read_text()) for r in runs}
    H = {r: json.loads((config.RUNS / r / "history.json").read_text())
         for r in runs if (config.RUNS / r / "history.json").exists()}
    families = present_families(runs)

    out = config.REPORTS
    out.mkdir(parents=True, exist_ok=True)
    chart_bpb(R, families, out / "bpb_comparison.png")
    has_curves = chart_finetune_curves(H, families, out / "finetune_curves.png")
    if "base" in H:
        chart_base_training(H["base"], out / "base_training.png")

    md = ["# Language model: train, infer, fine-tune, infer again\n",
          f"_Generated {date.today().isoformat()} by `llm/report.py`._\n",
          "A 12M-parameter language model was trained from scratch on children's stories, then fine-tuned on "
          "Shakespeare two ways: **full** (every weight) and **LoRA** (small adapter matrices, the base frozen). "
          "The pretrained SmolLM2-135M went through the same inference → fine-tune → inference loop. Every model "
          "is scored on held-out stories (the old domain: is it forgetting?) and held-out Shakespeare (the new "
          "domain: is it learning?).\n",
          "## Headline numbers\n",
          "| Model | Parameters | Trained in last stage | Saved size | Stories bits/byte | Shakespeare bits/byte | "
          "Generation speed |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        meta = R[r]["meta"]
        trained = meta.get("trainable_params")
        trained_txt = f"{trained:,} ({trained / meta['total_params']:.1%})" if trained else "— (downloaded)"
        size = R[r]["saved_size_mb"]
        size_txt = (f"{size:,.1f} MB" + (" adapter" if meta.get("mode") == "lora" else "")) if size else "—"
        md.append(f"| {label(r)} | {R[r]['params']:,} | {trained_txt} | {size_txt} | "
                  f"{R[r]['stories']['bits_per_byte']:.3f} | {R[r]['shakespeare']['bits_per_byte']:.3f} | "
                  f"{R[r]['speed']['tokens_per_sec']:,.0f} tokens/s |")
    md.append("\n![Bits per byte by model and domain](bpb_comparison.png)\n")

    ft_runs = [r for r in runs if R[r]["meta"].get("stage") == "finetune" and R[r]["meta"].get("from_run") in R]
    if ft_runs:
        md.append("## What fine-tuning changed\n")
        for r in ft_runs:
            meta = R[r]["meta"]
            b = R[meta["from_run"]]
            md.append(f"- **{label(r)}** (from {label(meta['from_run'])}; trained {meta['trainable_params']:,} of "
                      f"{meta['total_params']:,} parameters for {meta['steps']} steps, "
                      f"{meta['train_seconds'] / 60:.1f} min):\n"
                      f"  - Shakespeare bits/byte {change(b['shakespeare']['bits_per_byte'], R[r]['shakespeare']['bits_per_byte'])}, "
                      f"perplexity {change(b['shakespeare']['perplexity'], R[r]['shakespeare']['perplexity'])}\n"
                      f"  - Stories bits/byte {change(b['stories']['bits_per_byte'], R[r]['stories']['bits_per_byte'])}, "
                      f"perplexity {change(b['stories']['perplexity'], R[r]['stories']['perplexity'])}")
        md.append("- **Generation speed does not depend on fine-tuning.** A LoRA adapter is merged into the "
                  "weights before inference, so the fine-tuned model has exactly the base model's shape. Speed "
                  "differences in the table are measurement noise.\n")

    if has_curves:
        md.append("## Fine-tuning progress\n")
        md.append("![Fine-tuning curves](finetune_curves.png)\n")
        md.append("| Model | Step | Shakespeare bits/byte | Stories bits/byte |")
        md.append("|---|---:|---:|---:|")
        for r in ft_runs:
            steps = H[r]["steps"]
            for h in (steps[0], steps[len(steps) // 2], steps[-1]):
                md.append(f"| {label(r)} | {h['step']} | {h['shakespeare_bpb']:.3f} | {h['stories_bpb']:.3f} |")
        md.append("\n_Measured on a smaller held-out sample than the headline numbers, so values differ slightly._\n")

    md.append("## Generated text\n")
    md.append(f"Same prompts and sampling settings for every model (temperature {config.GEN['temperature']}, "
              f"top-k {config.GEN['top_k']}, {config.GEN['max_new_tokens']} new tokens, fixed seed). "
              "The prompt is shown in brackets.\n")
    for i, prompt in enumerate(config.PROMPTS):
        md.append(f"### Prompt {i + 1}: `{prompt.strip()}`\n")
        for r in runs:
            g = R[r]["generations"][i]
            md.append(f"**{label(r)}**\n\n```text\n[{g['prompt']}]{g['completion'].rstrip()}\n```\n")

    md.append("## All metrics\n")
    md.append("| Model | Domain | Bits/byte | Perplexity | Next-token accuracy | Tokens scored |")
    md.append("|---|---|---:|---:|---:|---:|")
    for r in runs:
        for d, dname in DOMAINS:
            m = R[r][d]
            md.append(f"| {label(r)} | {dname} | {m['bits_per_byte']:.3f} | {m['perplexity']:.2f} | "
                      f"{m['next_token_accuracy']:.1%} | {m['tokens_scored']:,} |")
    md.append("\nPerplexity and next-token accuracy depend on the tokenizer, so compare them only within one "
              "model family. Bits per byte compares across families.\n")

    if "base" in H:
        meta = H["base"]["meta"]
        md.append("## Tiny model training\n")
        md.append(f"{meta['steps']:,} steps × {meta['batch_size']} × {meta['context']} tokens = "
                  f"{meta['tokens_seen']:,} tokens ({meta['tokens_seen'] / meta['train_tokens']:.1f} passes over "
                  f"{meta['train_tokens']:,} tokens of stories) in {meta['train_seconds'] / 60:.1f} minutes.\n")
        md.append("![Tiny model training](base_training.png)\n")

    md.append("## What the terms mean\n")
    md.append("- **Token**: a piece of text, usually part of a word. The tiny model's tokenizer has 4,096 pieces "
              "and SmolLM2's has 49,152.\n"
              "- **Loss**: how surprised the model is by the true next token, on average (lower is better).\n"
              "- **Perplexity**: e^loss, roughly how many tokens the model is torn between at each step.\n"
              "- **Bits per byte**: loss per character of text, in bits. It doesn't depend on the tokenizer, so "
              "it's the fair way to compare different models.\n"
              "- **Next-token accuracy**: how often the model's single best guess is the true next token.\n"
              "- **Full fine-tune**: keep training every weight on the new data.\n"
              "- **LoRA** (low-rank adaptation): freeze the model and train small extra matrices next to its "
              "layers. Far fewer trainable parameters and a checkpoint of a few MB. It is often said to forget "
              "less than full fine-tuning; the stories column shows whether it did here.\n"
              "- **Forgetting**: getting worse at the old domain while learning the new one.")

    (out / "report.md").write_text("\n".join(md) + "\n")
    print(f"Wrote {out / 'report.md'} and charts in {out}/")


if __name__ == "__main__":
    main()
