from types import SimpleNamespace

import pytest

from rdagent.oai.utils import embedding as embedding_utils


class CharTokenizer:
    """Stand-in for a HuggingFace tokenizer that emits one token per character."""

    def encode(self, text, add_special_tokens=True):
        ids = [ord(c) for c in text]
        return SimpleNamespace(ids=[0, *ids, 1] if add_special_tokens else ids)

    def decode(self, ids, skip_special_tokens=True):
        special = {0, 1}
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i in special))


def test_trim_text_uses_model_tokenizer(monkeypatch) -> None:
    """A tokenizer that is much more expensive than tiktoken (e.g. WordPiece on code) must drive truncation."""
    monkeypatch.setattr(embedding_utils, "_get_hf_tokenizer", lambda model: CharTokenizer())

    tokenizer = CharTokenizer()
    model = "litellm_proxy/BAAI/bge-large-en-v1.5"
    text = " ".join(f"token_{i} = value_{i}" for i in range(200))

    assert len(tokenizer.encode(text).ids) > int(511 * 0.9)  # tiktoken count is well below the limit
    trimmed = embedding_utils.trim_text_for_embedding(text, model)

    assert len(tokenizer.encode(trimmed).ids) <= int(511 * 0.9)
    assert text.startswith(trimmed.rstrip())


def test_trim_text_keeps_short_text(monkeypatch) -> None:
    monkeypatch.setattr(embedding_utils, "_get_hf_tokenizer", lambda model: CharTokenizer())

    model = "litellm_proxy/BAAI/bge-large-en-v1.5"
    assert embedding_utils.trim_text_for_embedding("hello world", model) == "hello world"


def test_trim_text_falls_back_to_litellm_tokenizer(monkeypatch) -> None:
    monkeypatch.setattr(embedding_utils, "_get_hf_tokenizer", lambda model: None)

    model = "litellm_proxy/BAAI/bge-large-en-v1.5"
    text = " ".join(f"token_{i} = value_{i}" for i in range(1000))
    trimmed = embedding_utils.trim_text_for_embedding(text, model)

    assert embedding_utils.token_counter(model=model, text=trimmed) <= int(511 * 0.9)


if __name__ == "__main__":
    pytest.main()
