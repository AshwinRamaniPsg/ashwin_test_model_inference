#!/usr/bin/env bash
# LLM pipeline: train a tiny LM -> infer -> fine-tune (full, LoRA) -> infer -> compare,
# plus the same inference -> LoRA -> inference loop on the pretrained SmolLM2-135M.
#
#   ./run_llm.sh                      # everything, about 25 minutes on an Apple M5
#   SKIP_PRETRAINED=1 ./run_llm.sh    # tiny model only, about 12 minutes
#   caffeinate -i ./run_llm.sh        # keep the Mac awake so training is not paused by sleep
set -euo pipefail
cd "$(dirname "$0")"

step() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }
PRETRAINED=$([ "${SKIP_PRETRAINED:-0}" = "1" ] && echo "" || echo "pretrained")

step "1/6  Train a tiny language model from scratch on children's stories"
uv run python llm/train.py

step "2/6  Inference before fine-tuning"
uv run python llm/infer.py --run base $PRETRAINED

step "3/6  Fine-tune the tiny model on Shakespeare (full, then LoRA)"
uv run python llm/finetune.py --mode full
uv run python llm/finetune.py --mode lora

if [ -n "$PRETRAINED" ]; then
  step "4/6  Fine-tune pretrained SmolLM2-135M on Shakespeare with LoRA"
  uv run python llm/finetune.py --mode lora --from-run pretrained
else
  step "4/6  (skipped: SKIP_PRETRAINED=1)"
fi

step "5/6  Inference after fine-tuning"
uv run python llm/infer.py --run ft_full ft_lora ${PRETRAINED:+pretrained_lora}

step "6/6  Compare everything"
uv run python llm/report.py

printf '\nDone. Open reports/llm/report.md (e.g. `open reports/llm/report.md`).\n'
