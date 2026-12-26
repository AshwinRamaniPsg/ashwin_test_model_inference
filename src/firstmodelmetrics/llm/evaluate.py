"""Language-model metrics, text generation and speed."""

import math
import time

import torch
import torch.nn.functional as F

from . import config
from .data import token_stream


class EvalSet:
    """Held-out documents, tokenized once and cut into fixed windows."""

    def __init__(self, tokenizer, documents: list[str], context: int = config.CONTEXT):
        stream = token_stream(tokenizer, documents)
        n_bytes = sum(len(d.encode("utf-8")) + 1 for d in documents)
        self.bytes_per_token = n_bytes / len(stream)
        n = len(stream) // (context + 1)
        self.windows = stream[: n * (context + 1)].view(n, context + 1).long()


@torch.no_grad()
def score(model, eval_set: EvalSet, device, batch_size=8) -> dict:
    """How well the model predicts held-out text, token by token.

    loss                 average negative log-likelihood per token (natural log)
    perplexity           exp(loss): roughly "how many tokens it is choosing between"
    bits_per_byte        loss per character of text, in bits: comparable across tokenizers
    next_token_accuracy  how often its top guess for the next token is right
    """
    was_training = model.training
    model.eval()
    nll, correct, count = 0.0, 0, 0
    for i in range(0, len(eval_set.windows), batch_size):
        x = eval_set.windows[i : i + batch_size].to(device)
        logits = model(input_ids=x[:, :-1]).logits.float()
        target = x[:, 1:]
        nll += F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction="sum").item()
        correct += (logits.argmax(-1) == target).sum().item()
        count += target.numel()
    model.train(was_training)
    loss = nll / count
    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "bits_per_byte": loss / math.log(2) / eval_set.bytes_per_token,
        "next_token_accuracy": correct / count,
        "tokens_scored": count,
    }


def _prompt_ids(tokenizer, prompt, device):
    ids = [tokenizer.eos_token_id] + tokenizer.encode(prompt, add_special_tokens=False)
    return torch.tensor([ids], device=device)


@torch.no_grad()
def generate(model, tokenizer, device, prompts=config.PROMPTS, seed=config.SEED) -> list[dict]:
    """Sample a continuation of each prompt (same seed and settings for every model)."""
    model.eval()
    out = []
    for prompt in prompts:
        torch.manual_seed(seed)
        ids = _prompt_ids(tokenizer, prompt, device)
        gen = model.generate(ids, attention_mask=torch.ones_like(ids), pad_token_id=tokenizer.eos_token_id,
                             **config.GEN)
        text = tokenizer.decode(gen[0, ids.shape[1]:], skip_special_tokens=False)
        out.append({"prompt": prompt, "completion": text.split(tokenizer.eos_token)[0]})
    return out


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def speed(model, tokenizer, device, new_tokens=100) -> dict:
    """Generation speed for one prompt, greedy decoding, fixed length."""
    model.eval()
    ids = _prompt_ids(tokenizer, config.PROMPTS[0], device)
    kw = dict(attention_mask=torch.ones_like(ids), pad_token_id=tokenizer.eos_token_id, do_sample=False)
    model.generate(ids, max_new_tokens=10, **kw)  # warm-up
    _sync(device)
    t0 = time.perf_counter()
    gen = model.generate(ids, max_new_tokens=new_tokens, min_new_tokens=new_tokens, **kw)
    _sync(device)
    seconds = time.perf_counter() - t0
    return {"device": str(device), "generated_tokens": gen.shape[1] - ids.shape[1],
            "tokens_per_sec": (gen.shape[1] - ids.shape[1]) / seconds}
