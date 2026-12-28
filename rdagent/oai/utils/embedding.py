"""
Embedding utilities for handling token limits and text truncation.
"""

from functools import lru_cache
from typing import Any, Optional

from litellm import decode, encode, get_max_tokens, token_counter

from rdagent.log import rdagent_logger as logger
from rdagent.oai.llm_conf import LLM_SETTINGS

# Common embedding model token limits
EMBEDDING_MODEL_LIMITS = {
    "text-embedding-ada-002": 8191,
    "text-embedding-3-small": 8191,
    "text-embedding-3-large": 8191,
    "Qwen3-Embedding-8B": 32000,
    "Qwen3-Embedding-4B": 32000,
    "Qwen3-Embedding-0.6B": 32000,
    "bge-m3": 8191,
    "bce-embedding-base_v1": 511,
    "bge-large-zh-v1.5": 511,
    "bge-large-en-v1.5": 511,
}

# litellm provider prefixes that may be prepended to a HuggingFace repo id, e.g.
# "litellm_proxy/BAAI/bge-large-en-v1.5" -> "BAAI/bge-large-en-v1.5"
_HF_PROVIDER_PREFIXES = {
    "litellm_proxy",
    "huggingface",
    "hf",
    "openai",
    "azure",
    "cohere",
    "voyage",
    "gemini",
    "vertex_ai",
    "bedrock",
}


def _to_hf_repo_id(model: str) -> Optional[str]:
    """Extract the HuggingFace repo id from a litellm model name, or None if it isn't one."""
    parts = [p for p in model.split("/") if p]
    if len(parts) == 3 and parts[0] in _HF_PROVIDER_PREFIXES:
        return f"{parts[1]}/{parts[2]}"
    if len(parts) == 2 and parts[0] not in _HF_PROVIDER_PREFIXES:
        return model
    return None


@lru_cache(maxsize=8)
def _get_hf_tokenizer(model: str) -> Optional[Any]:
    """Best-effort loading of the tokenizer of a HuggingFace embedding model.

    litellm's ``token_counter``/``encode``/``decode`` fall back to a GPT (cl100k) tokenizer for
    embedding models it doesn't know. For BERT/WordPiece models (e.g. bge-*) that undercounts the
    real token count badly (code snippets are split into far more WordPiece tokens), so truncation
    based on it still produces over-long inputs that the embedding server rejects.
    """
    repo_id = _to_hf_repo_id(model)
    if repo_id is None:
        return None
    try:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_pretrained(repo_id)
        tokenizer.no_padding()
        tokenizer.no_truncation()
        return tokenizer
    except Exception as e:  # noqa: BLE001
        logger.warning(
            f"Failed to load HuggingFace tokenizer for {repo_id}, using litellm tokenizer instead: {e}"
        )
        return None


def _truncate_with_hf_tokenizer(text: str, tokenizer: Any, max_tokens: int) -> str:
    """Truncate text to at most ``max_tokens`` tokens (special tokens included) of ``tokenizer``."""
    enc_ids = tokenizer.encode(text, add_special_tokens=True).ids
    if len(enc_ids) <= max_tokens:
        return text
    keep_ids = enc_ids[:max_tokens]
    text_trunc = str(tokenizer.decode(keep_ids, skip_special_tokens=True))
    # decode + re-encode can shift the token count (e.g. punctuation gets merged), so verify and shrink if needed
    for _ in range(5):
        overflow = len(tokenizer.encode(text_trunc, add_special_tokens=True).ids) - max_tokens
        if overflow <= 0 or len(keep_ids) <= overflow:
            break
        keep_ids = keep_ids[: len(keep_ids) - overflow]
        text_trunc = str(tokenizer.decode(keep_ids, skip_special_tokens=True))
    return text_trunc


def get_embedding_max_tokens(model: str) -> int:
    """
    Get maximum token limit for embedding model.

    Three-level fallback strategy:
    1. Use litellm.get_max_tokens()
    2. Query EMBEDDING_MODEL_LIMITS mapping
    3. Use default value 8192

    Args:
        model: Model name

    Returns:
        Maximum token limit
    """
    # Remove prefix (e.g., "provider/model" -> "model")
    model_name = model.split("/")[-1] if "/" in model else model

    # Level 1: Try litellm
    try:
        max_tokens = get_max_tokens(model_name)
        if max_tokens and max_tokens > 0:
            return max_tokens
    except Exception as e:
        logger.warning(f"Failed to get max tokens for {model_name}: {e}")

    # Level 2: Query mapping table
    if model_name in EMBEDDING_MODEL_LIMITS:
        return EMBEDDING_MODEL_LIMITS[model_name]

    # Level 3: fallback to LLM_SETTINGS.embedding_max_length
    default_max_tokens = LLM_SETTINGS.embedding_max_length
    logger.warning(f"Unknown embedding model {model}, using default max_tokens={default_max_tokens}")
    return default_max_tokens


def trim_text_for_embedding(text: str, model: str, max_tokens: Optional[int] = None) -> str:
    """
    Truncate text for embedding model using encode/decode approach.

    Args:
        text: Input text
        model: Model name
        max_tokens: Maximum token limit, auto-detected if None. If still exceeds limit,
                   raises error directing user to set LLM_SETTINGS.embedding_max_length

    Returns:
        Truncated text
    """
    if not text:
        return ""

    # Get model's maximum token limit
    if max_tokens is None:
        max_tokens = get_embedding_max_tokens(model)

    # Apply safety margin
    safe_max_tokens = int(max_tokens * 0.9)

    # Cheap pre-check with litellm's (GPT) tokenizer. Loading the real HuggingFace tokenizer may
    # touch the network, so only do that when the text is close enough to the limit that a
    # tokenizer mismatch could matter (WordPiece tokenizes code into up to ~2x more tokens).
    approx_tokens = token_counter(model=model, text=text)
    if approx_tokens <= safe_max_tokens // 4:
        return text

    tokenizer = _get_hf_tokenizer(model)
    if tokenizer is not None:
        current_tokens = len(tokenizer.encode(text, add_special_tokens=True).ids)
        if current_tokens <= safe_max_tokens:
            return text

        logger.warning(
            f"Text too long for embedding model {model}: "
            f"{current_tokens} tokens > {safe_max_tokens} limit (with safety margin). "
            f"Truncating using {model} tokenizer."
        )
        text_trunc = _truncate_with_hf_tokenizer(text, tokenizer, safe_max_tokens)
        final_tokens = len(tokenizer.encode(text_trunc, add_special_tokens=True).ids)
        logger.warning(f"Truncation completed: {current_tokens} -> {final_tokens} tokens")

        return text_trunc

    # Fallback: litellm's tokenizer (accurate for models litellm knows, e.g. OpenAI embeddings)
    current_tokens = approx_tokens
    if current_tokens <= safe_max_tokens:
        return text

    logger.warning(
        f"Text too long for embedding model {model}: "
        f"{current_tokens} tokens > {safe_max_tokens} limit (with safety margin). "
        f"Truncating using encode/decode approach."
    )

    try:
        # Use encode/decode approach for precise truncation
        enc_ids = encode(model=model, text=text)
        enc_ids_trunc = enc_ids[:safe_max_tokens]
        text_trunc = str(decode(model=model, tokens=enc_ids_trunc) or "")
        # decode + re-encode can shift the token count slightly, so verify and shrink if needed
        for _ in range(5):
            overflow = token_counter(model=model, text=text_trunc) - safe_max_tokens
            if overflow <= 0 or len(enc_ids_trunc) <= overflow:
                break
            enc_ids_trunc = enc_ids_trunc[: len(enc_ids_trunc) - overflow]
            text_trunc = str(decode(model=model, tokens=enc_ids_trunc) or "")

        final_tokens = token_counter(model=model, text=text_trunc)
        logger.warning(f"Truncation completed: {current_tokens} -> {final_tokens} tokens")

        return text_trunc
    except Exception as e:
        raise RuntimeError(
            f"Failed to truncate text for embedding model {model}. "
            f"Please set LLM_SETTINGS.embedding_max_length to a smaller value. "
            f"Original error: {e}"
        ) from e


def truncate_content_list(content_list: list[str], model: str) -> list[str]:
    """
    Truncate a list of content strings.

    Args:
        content_list: List of content strings to truncate
        model: Model name

    Returns:
        List of truncated content strings
    """
    truncated_list = []
    for content in content_list:
        truncated_content = trim_text_for_embedding(content, model)
        truncated_list.append(truncated_content)

    return truncated_list
