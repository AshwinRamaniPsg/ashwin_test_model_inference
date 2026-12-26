"""Stage 5: compare runs side by side; write reports/report.md and its charts.

    uv run python report.py                       # base vs ft_head vs ft_full
    uv run python report.py --runs base ft_full   # any runs you like; the first is the baseline
"""

import argparse
import json
import math
from datetime import date

import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from firstmodelmetrics import config, data
from firstmodelmetrics.charts import (
    DPI, INK, INK_2, PALETTE, PT_PER_PX, PX, end_dot, header, plt, px_to_data, rounded_column,
)

LABELS = {"base": "Base (trained on clean)", "ft_head": "Fine-tuned, head only", "ft_full": "Fine-tuned, full"}
SETS = [("test_clean", "Clean test images"), ("test_shifted", "Shifted test images")]


def label(run):
    return LABELS.get(run, run)


def chart_accuracy(results, runs, colors, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=DPI)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.74, bottom=0.1)
    ax.set_xlim(-0.5, len(SETS) - 0.5)
    ax.set_ylim(0, 1)
    dx, _ = px_to_data(ax)
    width, gap = 24 * PX * dx, 16 * PX * dx
    total = len(runs) * width + (len(runs) - 1) * gap
    for gi, (key, _) in enumerate(SETS):
        for ri, run in enumerate(runs):
            left = gi - total / 2 + ri * (width + gap)
            value = results[run][key]["accuracy"]
            rounded_column(ax, left, width, value, colors[run])
            ax.text(left + width / 2, value + 0.02, f"{value:.1%}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(SETS)), [name for _, name in SETS], color=INK)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    header(fig, "Accuracy by model and test set", "Share of 10,000 test images classified correctly")
    fig.legend(handles=[Patch(facecolor=colors[r], label=label(r)) for r in runs], loc="upper left",
               bbox_to_anchor=(0.075, 0.86), ncol=len(runs), handlelength=1, handleheight=1, columnspacing=1.6)
    fig.savefig(path)
    plt.close(fig)


def chart_finetune_curves(histories, ft_runs, colors, path):
    panels = [("shifted_val_acc", "Shifted validation images (new domain)"),
              ("clean_val_acc", "Clean validation images (old domain)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), dpi=DPI, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.72, bottom=0.14, wspace=0.14)
    values = [h[k] for r in ft_runs for h in histories[r]["epochs"] for k, _ in panels]
    lo = math.floor((min(values) - 0.03) * 10) / 10
    max_epoch = max(h["epoch"] for r in ft_runs for h in histories[r]["epochs"])
    for ax, (key, title) in zip(axes, panels):
        before = histories[ft_runs[0]]["epochs"][0][key]
        ax.axhline(before, color=INK_2, lw=1.5 * PT_PER_PX, ls=(0, (4, 2.7)), zorder=2)
        ax.text(max_epoch + 2.6, before + 0.008, f"Before fine-tuning {before:.1%}",
                ha="right", va="bottom", color=INK_2, fontsize=7)
        ends = []
        for run in ft_runs:
            ep = [h["epoch"] for h in histories[run]["epochs"]]
            vals = [h[key] for h in histories[run]["epochs"]]
            ax.plot(ep, vals, color=colors[run], lw=2 * PT_PER_PX, solid_capstyle="round",
                    solid_joinstyle="round", zorder=3)
            end_dot(ax, ep[-1], vals[-1], colors[run])
            ends.append((ep[-1], vals[-1]))
        # Label line ends only when they sit well apart; close ends lean on the legend.
        ys = sorted(y for _, y in ends)
        if all(b - a >= 0.04 for a, b in zip(ys, ys[1:])):
            for x, y in ends:
                ax.text(x + 0.35, y, f"{y:.1%}", va="center", fontsize=7.5)
        ax.set_title(title, loc="left", fontsize=8.5, pad=8)
        ax.set_xlabel("Fine-tuning epoch")
        ax.set_xlim(-0.3, max_epoch + 2.7)
        ax.set_xticks(range(0, max_epoch + 1, 2))
    axes[0].set_ylim(lo, 1.0)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    header(fig, "Fine-tuning: learning the new domain vs forgetting the old",
            "Validation accuracy after each epoch of fine-tuning on 4,000 shifted images", left=0.07)
    handles = [Line2D([], [], color=colors[r], lw=2 * PT_PER_PX, label=label(r)) for r in ft_runs]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.065, 0.86), ncol=len(ft_runs), handlelength=1.8)
    fig.savefig(path)
    plt.close(fig)


def chart_base_training(history, path):
    eps = [h["epoch"] for h in history["epochs"]]
    series = [("train", "Training set", PALETTE[0]), ("val", "Validation set", PALETTE[1])]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), dpi=DPI)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.72, bottom=0.15, wspace=0.22)
    for ax, (metric, title) in zip(axes, [("loss", "Loss (lower is better)"), ("acc", "Accuracy")]):
        for split, _, color in series:
            vals = [h[f"{split}_{metric}"] for h in history["epochs"]]
            ax.plot(eps, vals, color=color, lw=2 * PT_PER_PX, solid_capstyle="round", solid_joinstyle="round")
            end_dot(ax, eps[-1], vals[-1], color)
        ax.set_title(title, loc="left", fontsize=8.5, pad=8)
        ax.set_xlabel("Epoch")
        ax.set_xticks(eps)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    header(fig, "Base model training", f"{len(eps)} epochs on 50,000 clean images", left=0.07)
    handles = [Line2D([], [], color=c, lw=2 * PT_PER_PX, label=n) for _, n, c in series]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.065, 0.86), ncol=2, handlelength=1.8)
    fig.savefig(path)
    plt.close(fig)


def chart_examples(images, labels, base_pred, ft_pred, ft_run, path, n_fixed=9, n_broken=3):
    """Shifted test images the fine-tuned model fixed (and a few it broke)."""
    base_ok, ft_ok = base_pred == labels, ft_pred == labels
    g = torch.Generator().manual_seed(config.SEED)
    fixed = torch.nonzero(~base_ok & ft_ok).flatten()
    broken = torch.nonzero(base_ok & ~ft_ok).flatten()
    picks = torch.cat([fixed[torch.randperm(len(fixed), generator=g)[:n_fixed]],
                       broken[torch.randperm(len(broken), generator=g)[:n_broken]]]).tolist()
    cols = 4
    rows = math.ceil(len(picks) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7.2, 2.0 * rows + 0.5), dpi=DPI)
    fig.subplots_adjust(left=0.02, right=0.98, top=1 - 0.75 / (2.0 * rows + 0.5), bottom=0.01, hspace=0.38, wspace=0.1)
    mark = lambda ok: "(right)" if ok else "(wrong)"  # noqa: E731
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, picks):
        ax.imshow(images[i, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"True: {config.CLASSES[labels[i]]}\n"
                     f"Base: {config.CLASSES[base_pred[i]]}  {mark(bool(base_ok[i]))}\n"
                     f"{label(ft_run).replace('Fine-tuned, ', 'FT ')}: {config.CLASSES[ft_pred[i]]}  {mark(bool(ft_ok[i]))}",
                     fontsize=7, loc="left", linespacing=1.4)
    fig.text(0.02, 0.995, f"Shifted test images: first {min(n_fixed, len(fixed))} fixed by fine-tuning, "
             f"last {min(n_broken, len(broken))} broken by it", fontsize=10, weight="bold", va="top")
    fig.savefig(path)
    plt.close(fig)


def flips(base, other):
    b = base["pred"] == base["label"]
    o = other["pred"] == other["label"]
    return {"fixed": int((~b & o).sum()), "broken": int((b & ~o).sum()),
            "still_right": int((b & o).sum()), "still_wrong": int((~b & ~o).sum())}


def pct(v):
    return f"{v:.1%}"


def pts(v):
    return f"{v * 100:+.1f} pts"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=["base", "ft_head", "ft_full"])
    args = p.parse_args()

    runs = [r for r in args.runs if (config.RUNS_DIR / r / "inference.json").exists()]
    missing = [r for r in args.runs if r not in runs]
    if missing:
        print(f"Skipping runs with no inference.json yet: {', '.join(missing)} (run infer.py on them first)")
    if not runs:
        raise SystemExit("Nothing to report.")
    base, others = runs[0], runs[1:]
    colors = {r: PALETTE[i % len(PALETTE)] for i, r in enumerate(runs)}
    results = {r: json.loads((config.RUNS_DIR / r / "inference.json").read_text()) for r in runs}
    histories = {r: json.loads((config.RUNS_DIR / r / "history.json").read_text()) for r in runs}
    preds = {r: torch.load(config.RUNS_DIR / r / "predictions.pt", weights_only=True) for r in runs}
    ft_runs = [r for r in runs if histories[r]["meta"].get("stage") == "finetune"]

    out = config.REPORTS_DIR
    out.mkdir(exist_ok=True)
    chart_accuracy(results, runs, colors, out / "accuracy_comparison.png")
    chart_base_training(histories[base], out / "base_training.png")
    if ft_runs:
        chart_finetune_curves(histories, ft_runs, colors, out / "finetune_curves.png")
        best_ft = max(ft_runs, key=lambda r: results[r]["test_shifted"]["accuracy"])
        x_shift, _ = data.get_splits()["test_shifted"]
        s = preds
        chart_examples(x_shift, s[base]["test_shifted"]["label"], s[base]["test_shifted"]["pred"],
                       s[best_ft]["test_shifted"]["pred"], best_ft, out / "examples.png")

    R = results
    md = ["# Train, infer, fine-tune, infer again\n",
          f"_Generated {date.today().isoformat()} by `report.py`. Baseline run: `{base}`._\n",
          "A small CNN was trained from scratch on clean Fashion-MNIST, then tested on clean images and on a "
          "**shifted** domain (each image rotated "
          f"{config.SHIFT_ROTATION_DEG[0]:g}–{config.SHIFT_ROTATION_DEG[1]:g}° with sensor noise "
          f"σ={config.SHIFT_NOISE_STD:g}). It was then fine-tuned on {config.FT_TRAIN_SIZE:,} shifted images "
          "it had never seen, and tested again.\n",
          "## Headline numbers\n",
          "| Model | Trainable params | Clean accuracy | Shifted accuracy | Shifted macro-F1 | Shifted ECE | Images/s |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        m = R[r]["meta"]
        md.append(f"| {label(r)} | {m['trainable_params']:,} | {pct(R[r]['test_clean']['accuracy'])} | "
                  f"{pct(R[r]['test_shifted']['accuracy'])} | {R[r]['test_shifted']['macro_f1']:.3f} | "
                  f"{R[r]['test_shifted']['ece']:.3f} | {R[r]['speed']['throughput_images_per_sec']:,.0f} |")
    md.append("\n![Accuracy by model and test set](accuracy_comparison.png)\n")

    if others:
        md.append("## What fine-tuning changed\n")
        for r in others:
            dc = R[r]["test_clean"]["accuracy"] - R[base]["test_clean"]["accuracy"]
            ds = R[r]["test_shifted"]["accuracy"] - R[base]["test_shifted"]["accuracy"]
            f = flips(preds[base]["test_shifted"], preds[r]["test_shifted"])
            md.append(f"- **{label(r)}**: shifted accuracy {pct(R[base]['test_shifted']['accuracy'])} → "
                      f"{pct(R[r]['test_shifted']['accuracy'])} ({pts(ds)}); clean accuracy "
                      f"{pct(R[base]['test_clean']['accuracy'])} → {pct(R[r]['test_clean']['accuracy'])} ({pts(dc)}). "
                      f"On shifted images it fixed {f['fixed']:,} the baseline got wrong and broke {f['broken']:,} "
                      f"it got right.")
        speeds = [R[r]["speed"]["throughput_images_per_sec"] for r in runs]
        md.append(f"- **Speed is unchanged** ({min(speeds):,.0f}–{max(speeds):,.0f} images/s; single image "
                  f"≈{R[base]['speed']['single_image_latency_ms_p50']:.2f} ms on {R[base]['speed']['device']}). "
                  "Fine-tuning changes the weights, not the architecture, so inference costs the same.\n")

        md.append("### Image by image (test sets, compared with the baseline)\n")
        md.append("| Model | Test set | Fixed | Broken | Net | Still right | Still wrong |")
        md.append("|---|---|---:|---:|---:|---:|---:|")
        for r in others:
            for key, name in SETS:
                f = flips(preds[base][key], preds[r][key])
                md.append(f"| {label(r)} | {name} | {f['fixed']:,} | {f['broken']:,} | "
                          f"{f['fixed'] - f['broken']:+,} | {f['still_right']:,} | {f['still_wrong']:,} |")
        md.append("")

        md.append("### Confidence and calibration on shifted images\n")
        md.append("A well-calibrated model's confidence matches its accuracy. A large gap means "
                  "it is sure of itself while wrong.\n")
        md.append("| Model | Accuracy | Mean confidence | Gap | Confidence when right | Confidence when wrong |")
        md.append("|---|---:|---:|---:|---:|---:|")
        for r in runs:
            m = R[r]["test_shifted"]
            md.append(f"| {label(r)} | {pct(m['accuracy'])} | {pct(m['mean_confidence'])} | "
                      f"{pts(m['mean_confidence'] - m['accuracy'])} | {pct(m['mean_confidence_when_correct'])} | "
                      f"{pct(m['mean_confidence_when_wrong'])} |")
        md.append("")

    if ft_runs:
        md.append("## Fine-tuning progress\n")
        md.append("![Fine-tuning curves](finetune_curves.png)\n")
        md.append("| Model | Epoch | Shifted val accuracy | Clean val accuracy |")
        md.append("|---|---:|---:|---:|")
        for r in ft_runs:
            eps = histories[r]["epochs"]
            for h in (eps[0], eps[len(eps) // 2], eps[-1]):
                md.append(f"| {label(r)} | {h['epoch']} | {pct(h['shifted_val_acc'])} | {pct(h['clean_val_acc'])} |")
        md.append("")

    md.append("## Per-class recall on shifted images\n")
    md.append("Recall = of all images of this class, the share the model labelled correctly.\n")
    md.append("| Class | " + " | ".join(label(r) for r in runs) + (f" | Change ({label(runs[-1])})" if others else "") + " |")
    md.append("|---|" + "---:|" * (len(runs) + (1 if others else 0)))
    for c in config.CLASSES:
        vals = [R[r]["test_shifted"]["per_class"][c]["recall"] for r in runs]
        row = f"| {c} | " + " | ".join(pct(v) for v in vals)
        if others:
            row += f" | {pts(vals[-1] - vals[0])}"
        md.append(row + " |")
    md.append("")

    md.append("## Most common mistakes on shifted images\n")
    for r in runs:
        tops = ", ".join(f"{t['true']} → {t['predicted']} ({t['count']})" for t in R[r]["test_shifted"]["top_confusions"][:3])
        md.append(f"- **{label(r)}**: {tops}")
    md.append("")

    if ft_runs:
        md.append("## Examples\n")
        md.append("![Example predictions](examples.png)\n")
    md.append("## Base model training\n")
    md.append("![Base training curves](base_training.png)\n")
    md.append("## What the metrics mean\n")
    md.append("- **Accuracy**: share of images classified correctly.\n"
              "- **Macro-F1**: F1 (balance of precision and recall) averaged over the 10 classes equally; "
              "it drops if the model ignores some classes.\n"
              "- **ECE** (expected calibration error): average gap between confidence and accuracy, "
              "0 is perfect.\n"
              "- **Fixed / broken**: images whose prediction went from wrong to right / right to wrong "
              "compared with the baseline. Accuracy hides that both happen at once.\n"
              "- **Images/s**: batched inference throughput (batch 256) on this machine.")

    (out / "report.md").write_text("\n".join(md) + "\n")
    print(f"Wrote {out / 'report.md'} and charts in {out}/")


if __name__ == "__main__":
    main()
