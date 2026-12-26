# firstmodelmetrics

Two hands-on projects that follow the same loop (**train → inference → fine-tune → inference again → compare**) and measure exactly what fine-tuning changes.

| Project | Model | Fine-tuned on | Time on an Apple M5 | Run it |
|---|---|---|---|---|
| 1. Image classifier | Small CNN (288K parameters), Fashion-MNIST clothing images | Rotated, noisy photos | ~1 minute | `./run_all.sh` |
| 2. Language model | Tiny LLM (12M) trained here, plus pretrained SmolLM2-135M | Shakespeare | ~25 minutes | `./run_llm.sh` |

Everything runs on the Apple Silicon GPU (MPS) when available, else CUDA, else CPU. Both projects fit in 16 GB of memory.

## Setup (once)

You need [uv](https://docs.astral.sh/uv/). It installs the right Python (3.12) and the packages; the system `python3` is not used.

```bash
# only if `uv --version` fails:
curl -LsSf https://astral.sh/uv/install.sh | sh

cd ~/go/src/firstmodelmetrics
uv sync          # creates .venv with PyTorch, torchvision, transformers, peft, matplotlib
```

Datasets and models download automatically on first use (Fashion-MNIST ~30 MB, stories + Shakespeare ~43 MB, SmolLM2-135M ~270 MB).

---

## Project 1: image classifier

| Stage | Script | What happens |
|---|---|---|
| 1. Train | `train.py` | A small CNN learns Fashion-MNIST (10 clothing classes) from scratch on 50,000 clean images. |
| 2. Inference | `infer.py` | Classifies 10,000 clean test images and 10,000 **shifted** ones (rotated 10–30° with sensor noise, standing in for real-world photos). Saves accuracy, F1, calibration, per-class scores, confusions and speed. |
| 3. Fine-tune | `finetune.py` | Continues training on 4,000 shifted images it has never seen, two ways: **head** (freeze all but the last layer) and **full** (retrain all layers). |
| 4. Inference again | `infer.py` | Same tests on the fine-tuned models. |
| 5. Compare | `report.py` | Writes `reports/report.md` with tables and charts: what improved, what got worse (forgetting), which images flipped. |

### Run everything (~1 minute)

```bash
./run_all.sh
open reports/report.md
```

### Run stage by stage

```bash
uv run python train.py                         # 1. -> runs/base/model.pt, history.json
uv run python infer.py --run base              # 2. -> runs/base/inference.json, predictions.pt
uv run python finetune.py --mode head          # 3. -> runs/ft_head/
uv run python finetune.py --mode full          #    -> runs/ft_full/
uv run python infer.py --run ft_head ft_full   # 4.
uv run python report.py                        # 5. -> reports/report.md + charts
```

Options (every script takes `--help`):

```bash
uv run python train.py --epochs 4 --out base_short
uv run python finetune.py --mode full --epochs 3 --lr 1e-4 --out ft_gentle
uv run python finetune.py --mode full --from-run base_short
uv run python infer.py --run ft_gentle
uv run python report.py --runs base ft_full ft_gentle        # first run = baseline
```

### Results from the first run

| Model | Trainable params | Clean accuracy | Shifted accuracy | Speed |
|---|---:|---:|---:|---:|
| Base | 288,170 | 93.3% | 48.1% | ~40K images/s |
| Fine-tuned, head only | 1,290 | 88.8% | 74.2% | same |
| Fine-tuned, full | 288,170 | 90.1% | 84.1% | same |

Fine-tuning recovered most of the accuracy on the shifted domain but cost 3–5 points on clean images: this loss is called *catastrophic forgetting*.

### Experiments to try

Settings are in `src/firstmodelmetrics/config.py`.

- **Change the shift** (`SHIFT_ROTATION_DEG`, `SHIFT_NOISE_STD`), then redo stages 2–5. The base model was trained on clean images, so it doesn't need retraining.
- **Less fine-tuning data**: lower `FT_TRAIN_SIZE` (for example 500).
- **Gentler fine-tuning**: fewer epochs or a smaller `--lr`; watch the trade-off in `finetune_curves.png`.
- **Reduce forgetting**: mix some clean images into the fine-tuning set (*replay*).

---

## Project 2: language model

The same loop for text, in two tracks:

- **Track A, from scratch:** train a 12M-parameter Llama-style model on ~47,000 children's stories (TinyStories), then fine-tune it on Shakespeare.
- **Track B, pretrained:** take SmolLM2-135M, a real small LLM from Hugging Face, and fine-tune it on Shakespeare the same way.

Fine-tuning comes in two flavours, the language-model version of "head only vs full":

- **Full:** update every weight.
- **LoRA:** freeze the model and train small adapter matrices beside its layers. That's under 3% of the parameters, and the result is a checkpoint of a few MB.

Every model is scored on held-out **stories** (old domain: is it forgetting?) and held-out **Shakespeare** (new domain: is it learning?). It also writes a completion for the same three prompts, so you can read the difference fine-tuning makes.

| Stage | Script | What happens |
|---|---|---|
| 1. Train | `llm/train.py` | Trains a 4,096-piece tokenizer and the tiny model on stories (2,000 steps, ~8 min). |
| 2. Inference | `llm/infer.py` | Bits per byte, perplexity and next-token accuracy on both domains, generation speed, sample completions. |
| 3. Fine-tune | `llm/finetune.py` | Full or LoRA fine-tuning on Shakespeare, measuring both domains every 30 steps. |
| 4. Inference again | `llm/infer.py` | Same measurements on the fine-tuned models. |
| 5. Compare | `llm/report.py` | Writes `reports/llm/report.md`: tables, charts and every model's generated text side by side. |

### Run everything (~25 minutes)

```bash
./run_llm.sh
open reports/llm/report.md
```

To run only the tiny model (Track A, ~12 minutes): `SKIP_PRETRAINED=1 ./run_llm.sh`.

### Run stage by stage

```bash
# 1. Train the tiny model from scratch            -> runs/llm/base/
uv run python llm/train.py

# 2. Inference before fine-tuning                  -> runs/llm/<run>/inference.json
uv run python llm/infer.py --run base pretrained   # 'pretrained' = SmolLM2-135M from Hugging Face

# 3. Fine-tune on Shakespeare
uv run python llm/finetune.py --mode full                          # tiny model -> runs/llm/ft_full/
uv run python llm/finetune.py --mode lora                          # tiny model -> runs/llm/ft_lora/
uv run python llm/finetune.py --mode lora --from-run pretrained    # SmolLM2   -> runs/llm/pretrained_lora/

# 4. Inference after fine-tuning
uv run python llm/infer.py --run ft_full ft_lora pretrained_lora

# 5. Compare                                       -> reports/llm/report.md + charts
uv run python llm/report.py
```

Options (every script takes `--help`):

```bash
uv run python llm/train.py --steps 300 --out base_quick            # a 1-minute training run
uv run python llm/finetune.py --mode lora --lora-rank 32 --out ft_lora32
uv run python llm/finetune.py --mode full --from-run pretrained    # full fine-tune of SmolLM2 (~540 MB checkpoint)
uv run python llm/finetune.py --mode lora --steps 100 --lr 1e-3    # shorter / different learning rate
uv run python llm/infer.py --run ft_lora32 pretrained_full
uv run python llm/report.py                                        # includes every run that has results
```

### What gets written

```
data/llm/                 stories + Shakespeare text (git-ignored)
runs/llm/<run>/
  model.safetensors       full weights (base, ft_full), or
  adapter_model.safetensors   the LoRA adapter only (ft_lora, pretrained_lora)
  tokenizer.json          the tokenizer the model uses
  meta.json, history.json how it was trained; metrics during training
  inference.json          scores on both domains, speed, generated text
reports/llm/
  report.md               the comparison (open this)
  bpb_comparison.png, finetune_curves.png, base_training.png
```

The pretrained SmolLM2 weights live in the Hugging Face cache (`~/.cache/huggingface`), not in `runs/`.

### Results from the first run

Bits per byte: lower is better, and it compares fairly across models.

| Model | Trained in fine-tuning | Saved size | Stories (old) bits/byte | Shakespeare (new) bits/byte | Speed |
|---|---:|---:|---:|---:|---:|
| Tiny model (trained here in 7 min) | — | 48.8 MB | 0.732 | 3.731 | ~950 tokens/s |
| Tiny, full fine-tune | 12.2M (100%) | 48.8 MB | 1.367 | 2.100 | same |
| Tiny, LoRA fine-tune | 350K (2.8%) | 1.4 MB adapter | 1.395 | 2.349 | same |
| SmolLM2-135M (pretrained) | — | 269 MB | 0.759 | 1.543 | ~185 tokens/s |
| SmolLM2, LoRA fine-tune | 2.4M (1.8%) | 9.8 MB adapter | 0.864 | 1.434 | same |

What it shows:

- **A specialist can beat a generalist on its home turf.** After 7 minutes of training, the 12M tiny model scores better on stories than the 11× larger SmolLM2, but it's lost on Shakespeare.
- **Fine-tuning a small model forgets a lot.** The tiny model picked up Shakespeare's format (speaker names, verse lines) but its error on stories nearly doubled.
- **LoRA didn't forget less here.** It learned less than full fine-tuning and forgot about as much, likely because of its high learning rate (`--lr 2e-3`). Try `--lr 5e-4`.
- **Small metric changes can mean big behaviour changes.** SmolLM2 improved only 7% on Shakespeare. But prompted with `ROMEO:`, the pretrained model writes an encyclopedia-style paragraph, and with the 9.8 MB LoRA adapter it writes verse. Read the samples in the report.
- **Inference speed doesn't change with fine-tuning.** Speed depends on model size: SmolLM2 is 11× bigger and about 5× slower.

### Experiments to try

Settings are in `src/firstmodelmetrics/llm/config.py`.

- **A bigger pretrained model**: set `PRETRAINED_ID` to `HuggingFaceTB/SmolLM2-360M` (fits in 16 GB with LoRA; lower `--batch-size` to 8 if memory runs short).
- **Your own prompts**: edit `PROMPTS` and rerun `llm/infer.py` and `llm/report.py`. No retraining is needed.
- **Longer training**: `llm/train.py --steps 6000` gives a noticeably more fluent tiny model (about 25 minutes).
- **LoRA rank**: try `--lora-rank 2` and `--lora-rank 64` and compare learning against forgetting.

### Troubleshooting

- **Keep the Mac awake on long runs**: if the Mac sleeps, training pauses until it wakes. Run `caffeinate -i ./run_llm.sh` to prevent sleep.
- **"You are sending unauthenticated requests to the HF Hub"**: harmless. Downloads work without an account.
- **Out of memory**: lower `--batch-size` (for example 8) for fine-tuning, or close other apps.
- **`No model at runs/llm/...`**: run the stages in order; fine-tuning and inference need the earlier runs.

---

## General troubleshooting

- **`uv: command not found`**: install it (see Setup), then open a new terminal.
- **Runs on CPU, not `mps`**: needs an Apple Silicon Mac with macOS 12.3 or later. CPU works too, just slower.
- **Download fails**: check your connection and rerun. Partial files in `data/` can be deleted safely.

## Moving to another Mac

Copy the folder (without `.venv/`, `data/`, `runs/`), install uv, then `uv sync` and run either script. `uv.lock` pins the exact package versions, so results are reproducible.
