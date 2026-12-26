"""LLM stages 2 and 4: measure models on both domains, generate text, time generation.

For each run it scores held-out stories (old domain) and held-out Shakespeare
(new domain), writes a completion for each prompt, and saves everything to
runs/llm/<run>/inference.json.

    uv run python llm/infer.py --run base
    uv run python llm/infer.py --run pretrained
    uv run python llm/infer.py --run ft_full ft_lora pretrained_lora
"""

import argparse
import json
import textwrap

from firstmodelmetrics.llm import config
from firstmodelmetrics.llm.data import eval_documents
from firstmodelmetrics.llm.engine import get_device
from firstmodelmetrics.llm.evaluate import EvalSet, generate, score, speed
from firstmodelmetrics.llm.modeling import count_params, load_model, read_meta, resolve, saved_size_mb


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", nargs="+", default=["base"], help="run name(s) under runs/llm/, or 'pretrained'")
    args = p.parse_args()

    device = get_device()
    documents = eval_documents()
    for run in args.run:
        model, tokenizer = load_model(run, device)
        print(f"\n== {run} ({resolve(run)}) ==")
        results = {"run": run, "meta": read_meta(run), "params": count_params(model),
                   "saved_size_mb": saved_size_mb(run)}
        for name, docs in documents.items():
            m = score(model, EvalSet(tokenizer, docs), device)
            results[name] = m
            print(f"{name:12s} bits/byte {m['bits_per_byte']:.3f}  perplexity {m['perplexity']:8.2f}  "
                  f"next-token accuracy {m['next_token_accuracy']:6.2%}")
        results["speed"] = speed(model, tokenizer, device)
        print(f"speed        {results['speed']['tokens_per_sec']:,.0f} tokens/s generated on {device}")
        results["generations"] = generate(model, tokenizer, device)
        for g in results["generations"]:
            body = textwrap.indent((g["prompt"] + g["completion"]).strip(), "    ")
            print(f"--- prompt {g['prompt']!r}\n{body}")

        out = config.RUNS / run
        out.mkdir(parents=True, exist_ok=True)
        (out / "inference.json").write_text(json.dumps(results, indent=2))
        print(f"Saved {out / 'inference.json'}")


if __name__ == "__main__":
    main()
