"""NLP Tokenizer utilities — load, save, and manage tokenizers.

Provides helpers for:
- Loading tokenizers from HF Hub or local path
- Saving tokenizers alongside checkpoints
- Creating custom tokenizers for non-HF use cases
"""

from pathlib import Path
from typing import Optional
import logging

logger = logging.getLogger(__name__)


def load_tokenizer(
    pretrained_name: str = "bert-base-uncased",
    cache_dir: Optional[str] = None,
    **kwargs,
):
    """Load a HuggingFace tokenizer.

    Args:
        pretrained_name: HF model name or local path.
        cache_dir: Cache directory for downloaded models.
        **kwargs: Extra args passed to AutoTokenizer.from_pretrained().

    Returns:
        HuggingFace tokenizer instance.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_name,
        cache_dir=cache_dir,
        **kwargs,
    )

    logger.info(
        f"Tokenizer loaded: {pretrained_name} "
        f"(vocab_size={tokenizer.vocab_size})"
    )
    return tokenizer


def save_tokenizer(tokenizer, output_dir: Path):
    """Save tokenizer to a directory.

    Args:
        tokenizer: HuggingFace tokenizer.
        output_dir: Directory to save tokenizer files.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(output_dir))
    logger.info(f"Tokenizer saved to {output_dir}")


def get_tokenizer_config(tokenizer) -> dict:
    """Extract tokenizer configuration for logging.

    Returns:
        Dict with useful tokenizer metadata.
    """
    return {
        "vocab_size": tokenizer.vocab_size,
        "max_length": tokenizer.model_max_length,
        "pad_token": str(tokenizer.pad_token),
        "cls_token": str(tokenizer.cls_token),
        "sep_token": str(tokenizer.sep_token),
        "unk_token": str(tokenizer.unk_token),
    }
