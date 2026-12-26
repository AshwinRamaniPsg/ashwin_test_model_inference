"""Settings shared by every LLM stage."""

from firstmodelmetrics.config import DATA_DIR, REPORTS_DIR, RUNS_DIR

DATA = DATA_DIR / "llm"
RUNS = RUNS_DIR / "llm"
REPORTS = REPORTS_DIR / "llm"

SEED = 0
EOS = "<|endoftext|>"

# Old domain: simple children's stories. New domain: Shakespeare's plays.
TINYSTORIES_REPO = "roneneldan/TinyStories"
TINYSTORIES_FILES = ["TinyStoriesV2-GPT4-valid.txt", "TinyStories-valid.txt"]
SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
STORIES_VAL_COUNT = 2_000      # stories held out from training, for evaluation
SHAKESPEARE_TRAIN_FRACTION = 0.9

# The pretrained model for the second track (any Hugging Face causal LM works).
PRETRAINED_ID = "HuggingFaceTB/SmolLM2-135M"

# The tiny model trained from scratch (Llama architecture, ~12M parameters).
TINY = dict(vocab_size=4096, hidden_size=384, intermediate_size=1024, num_hidden_layers=6,
            num_attention_heads=6, num_key_value_heads=6)
CONTEXT = 256                  # tokens the model sees at once

# Evaluation: how much held-out text to score (more = slower, steadier numbers).
EVAL_STORIES = 400             # final inference
EVAL_SHAKESPEARE_CHARS = None  # None = the whole held-out Shakespeare (~110K characters)
QUICK_EVAL_STORIES = 120       # evaluation during training
QUICK_EVAL_SHAKESPEARE_CHARS = 40_000

# Generation: the same prompts and sampling settings for every model.
PROMPTS = [
    "Once upon a time, there was a little",
    "The king looked at his son and said",
    "ROMEO:\n",
]
GEN = dict(max_new_tokens=100, do_sample=True, temperature=0.8, top_k=40)

# Display names, in report order.
LABELS = {
    "base": "Tiny model (trained here)",
    "ft_full": "Tiny, full fine-tune",
    "ft_lora": "Tiny, LoRA fine-tune",
    "pretrained": "SmolLM2-135M (pretrained)",
    "pretrained_full": "SmolLM2, full fine-tune",
    "pretrained_lora": "SmolLM2, LoRA fine-tune",
}
