#!/usr/bin/env bash
# Run the whole pipeline: train -> infer -> fine-tune (two ways) -> infer -> report.
set -euo pipefail
cd "$(dirname "$0")"

step() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }

step "1/5  Train the base model on clean images"
uv run python train.py

step "2/5  Inference with the base model"
uv run python infer.py --run base

step "3/5  Fine-tune on shifted images (head only, then full)"
uv run python finetune.py --mode head
uv run python finetune.py --mode full

step "4/5  Inference with the fine-tuned models"
uv run python infer.py --run ft_head ft_full

step "5/5  Compare everything"
uv run python report.py

printf '\nDone. Open reports/report.md (e.g. `open reports/report.md`).\n'
