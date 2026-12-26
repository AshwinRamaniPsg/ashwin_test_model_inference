"""Build the tiny model and its tokenizer; load any run (full model or LoRA adapter)."""

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from transformers.utils import logging as hf_logging

from . import config

hf_logging.disable_progress_bar()


def train_tokenizer(documents: list[str]) -> PreTrainedTokenizerFast:
    """Byte-level BPE: learns the 4,096 most useful text pieces; any text can still be encoded."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=config.TINY["vocab_size"], special_tokens=[config.EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), min_frequency=2,
    )
    tok.train_from_iterator(documents, trainer=trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=config.EOS, bos_token=config.EOS,
                                   pad_token=config.EOS, model_max_length=config.CONTEXT)


def build_tiny_model(tokenizer) -> LlamaForCausalLM:
    eos = tokenizer.eos_token_id
    cfg = LlamaConfig(**config.TINY, max_position_embeddings=config.CONTEXT, tie_word_embeddings=True,
                      bos_token_id=eos, eos_token_id=eos, pad_token_id=eos, attn_implementation="sdpa")
    return LlamaForCausalLM(cfg)


def resolve(run: str):
    """A run name -> where its model lives: a folder under runs/llm, or a Hugging Face id."""
    return config.PRETRAINED_ID if run == "pretrained" else config.RUNS / run


def read_meta(run: str) -> dict:
    path = config.RUNS / run / "meta.json"
    if path.exists():
        return json.loads(path.read_text())
    if run == "pretrained":
        return {"stage": "pretrained", "model_id": config.PRETRAINED_ID}
    return {}


def load_model(run: str, device):
    """Load a run for inference or further training. LoRA runs are merged into their base."""
    src = resolve(run)
    if isinstance(src, Path):
        if not src.exists():
            raise SystemExit(f"No model at {src}. Run the earlier stages first (see README).")
        if (src / "adapter_config.json").exists():
            from peft import PeftModel

            base, tokenizer = load_model(read_meta(run)["from_run"], device)
            model = PeftModel.from_pretrained(base, src).merge_and_unload()
            return model.to(device).eval(), tokenizer
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32, attn_implementation="sdpa")
    tokenizer = AutoTokenizer.from_pretrained(src)
    return model.to(device).eval(), tokenizer


def count_params(model, trainable_only=False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def saved_size_mb(run: str):
    """Disk space for the run's weights (the adapter alone, for LoRA runs)."""
    src = resolve(run)
    if isinstance(src, Path):
        files = list(src.glob("*.safetensors"))
    else:
        try:
            from huggingface_hub import hf_hub_download

            files = [Path(hf_hub_download(src, "model.safetensors"))]
        except Exception:
            return None
    return sum(f.stat().st_size for f in files) / 1e6 if files else None
