"""Download and split the two text domains; turn text into token streams."""

import random
import urllib.request

import torch
from huggingface_hub import hf_hub_download

from . import config


def _tinystories_path(name):
    path = config.DATA / name
    if not path.exists():
        print(f"Downloading {name} ...")
        hf_hub_download(config.TINYSTORIES_REPO, name, repo_type="dataset", local_dir=config.DATA)
    return path


def _shakespeare_path():
    path = config.DATA / "tinyshakespeare.txt"
    if not path.exists():
        print("Downloading tinyshakespeare.txt ...")
        config.DATA.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(config.SHAKESPEARE_URL, path)
    return path


def load_stories() -> tuple[list[str], list[str]]:
    """(train stories, held-out stories). Each story is one document."""
    stories = []
    for name in config.TINYSTORIES_FILES:
        parts = _tinystories_path(name).read_text(encoding="utf-8").split(config.EOS)
        # The first piece of each file is the tail of a story cut in half: skip it.
        stories += [p.strip() for p in parts[1:] if p.strip()]
    random.Random(config.SEED).shuffle(stories)
    return stories[config.STORIES_VAL_COUNT:], stories[: config.STORIES_VAL_COUNT]


def load_shakespeare() -> tuple[str, str]:
    """(train text, held-out text), split at a speech boundary near 90%."""
    text = _shakespeare_path().read_text(encoding="utf-8")
    cut = text.index("\n\n", int(len(text) * config.SHAKESPEARE_TRAIN_FRACTION)) + 2
    return text[:cut], text[cut:]


def eval_documents(quick=False) -> dict[str, list[str]]:
    """The held-out text every model is scored on, per domain."""
    _, val_stories = load_stories()
    _, val_shakespeare = load_shakespeare()
    n_stories = config.QUICK_EVAL_STORIES if quick else config.EVAL_STORIES
    chars = config.QUICK_EVAL_SHAKESPEARE_CHARS if quick else config.EVAL_SHAKESPEARE_CHARS
    return {"stories": val_stories[:n_stories], "shakespeare": [val_shakespeare[:chars]]}


def token_stream(tokenizer, documents: list[str]) -> torch.Tensor:
    """Concatenate documents into one stream of token ids, each preceded by end-of-text."""
    eos = tokenizer.eos_token_id
    ids = []
    for doc_ids in tokenizer(documents, add_special_tokens=False, verbose=False)["input_ids"]:
        ids.append(eos)
        ids.extend(doc_ids)
    return torch.tensor(ids, dtype=torch.int32)


def sample_batch(stream: torch.Tensor, batch_size: int, context: int, generator) -> torch.Tensor:
    """Random windows of context+1 tokens: the model reads the first `context` and predicts the next."""
    starts = torch.randint(0, len(stream) - context - 1, (batch_size,), generator=generator)
    return torch.stack([stream[s : s + context + 1] for s in starts.tolist()]).long()
