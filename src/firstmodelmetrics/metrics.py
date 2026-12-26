"""Classification metrics computed from logits and true labels."""

import torch
import torch.nn.functional as F


def expected_calibration_error(conf: torch.Tensor, correct: torch.Tensor, n_bins: int = 15) -> float:
    """How far confidence is from accuracy, on average. 0 means perfectly calibrated:
    when the model says 80%, it is right 80% of the time."""
    edges = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            gap = (conf[in_bin].mean() - correct[in_bin].float().mean()).abs()
            ece += in_bin.float().mean().item() * gap.item()
    return ece


def _mean_or_none(t: torch.Tensor):
    return t.mean().item() if t.numel() else None


def classification_metrics(logits: torch.Tensor, labels: torch.Tensor, class_names: list[str]) -> dict:
    probs = logits.softmax(1)
    conf, pred = probs.max(1)
    correct = pred == labels
    k = len(class_names)

    # Rows are the true class, columns the predicted class.
    cm = torch.zeros(k, k, dtype=torch.long)
    cm.index_put_((labels, pred), torch.ones_like(labels), accumulate=True)
    tp = cm.diag().float()
    precision = tp / cm.sum(0).clamp(min=1)
    recall = tp / cm.sum(1).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)

    off_diag = cm.clone()
    off_diag.fill_diagonal_(0)
    counts, flat_idx = off_diag.flatten().topk(5)
    top_confusions = [
        {"true": class_names[i // k], "predicted": class_names[i % k], "count": c}
        for c, i in zip(counts.tolist(), flat_idx.tolist())
        if c > 0
    ]

    return {
        "n": len(labels),
        "accuracy": correct.float().mean().item(),
        "macro_f1": f1.mean().item(),
        "nll_loss": F.cross_entropy(logits, labels).item(),
        "mean_confidence": conf.mean().item(),
        "mean_confidence_when_correct": _mean_or_none(conf[correct]),
        "mean_confidence_when_wrong": _mean_or_none(conf[~correct]),
        "ece": expected_calibration_error(conf, correct),
        "per_class": {
            name: {
                "precision": precision[i].item(),
                "recall": recall[i].item(),
                "f1": f1[i].item(),
                "support": int(cm[i].sum()),
            }
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
        "top_confusions": top_confusions,
    }
