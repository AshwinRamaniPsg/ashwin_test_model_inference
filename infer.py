"""Stage 2 (and 4): run inference with a saved model and record its metrics.

Evaluates on the clean test set and on the shifted test set (the new domain),
times inference, and saves every prediction so runs can be compared image by image.

    uv run python infer.py --run base
    uv run python infer.py --run ft_head ft_full
"""

import argparse
import json

import torch

from firstmodelmetrics import config, data
from firstmodelmetrics.engine import benchmark, get_device, load_checkpoint, predict
from firstmodelmetrics.metrics import classification_metrics

TEST_SETS = ["test_clean", "test_shifted"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", nargs="+", default=["base"], help="run name(s) under runs/")
    args = p.parse_args()

    device = get_device()
    splits = data.get_splits()

    for run in args.run:
        run_dir = config.RUNS_DIR / run
        model, meta = load_checkpoint(run_dir / "model.pt", device)
        results = {"run": run, "meta": meta}
        predictions = {}

        print(f"\n== {run} ==")
        for name in TEST_SETS:
            x, y = splits[name]
            logits = predict(model, x, device)
            m = classification_metrics(logits, y, config.CLASSES)
            results[name] = m
            conf, pred = logits.softmax(1).max(1)
            predictions[name] = {"pred": pred, "conf": conf, "label": y}
            print(f"{name:13s} accuracy {m['accuracy']:6.2%}  macro-F1 {m['macro_f1']:.3f}"
                  f"  mean confidence {m['mean_confidence']:6.2%}  ECE {m['ece']:.3f}")

        results["speed"] = benchmark(model, device)
        s = results["speed"]
        print(f"speed         {s['throughput_images_per_sec']:,.0f} images/s (batch {s['batch_size']}),"
              f"  single image p50 {s['single_image_latency_ms_p50']:.2f} ms on {s['device']}")

        (run_dir / "inference.json").write_text(json.dumps(results, indent=2))
        torch.save(predictions, run_dir / "predictions.pt")
        print(f"Saved {run_dir / 'inference.json'}")


if __name__ == "__main__":
    main()
