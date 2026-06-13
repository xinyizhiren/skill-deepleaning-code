"""NLP Dataset — tokenization-based text classification dataset.

Pattern:
    - Accept raw texts + labels in __init__
    - Tokenize on-the-fly or accept pre-tokenized inputs
    - Support both single-sentence and sentence-pair tasks
    - Compatible with HuggingFace Transformers tokenizers

Usage:
    dataset = TextClassificationDataset(
        texts=["I love this!", "Terrible product."],
        labels=[1, 0],
        tokenizer=tokenizer,
        max_length=128,
    )
    loader = DataLoader(dataset, batch_size=32)
"""

import torch
from torch.utils.data import Dataset
from typing import List, Optional, Dict, Union, Tuple


class TextClassificationDataset(Dataset):
    """Text classification dataset with tokenization.

    Args:
        texts: List of input text strings.
        labels: List of integer labels.
        tokenizer: HuggingFace tokenizer (AutoTokenizer).
        max_length: Maximum sequence length for tokenization.
        text_pair: Optional list of second sentences (for NLI, QA, etc.).

    Example:
        >>> from transformers import AutoTokenizer
        >>> tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        >>> dataset = TextClassificationDataset(
        ...     texts=["Hello world", "Goodbye"],
        ...     labels=[0, 1],
        ...     tokenizer=tokenizer,
        ...     max_length=128,
        ... )
        >>> input_ids, attention_mask, token_type_ids, label = dataset[0]
    """

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 512,
        text_pair: Optional[List[str]] = None,
    ):
        assert len(texts) == len(labels), (
            f"Mismatch: {len(texts)} texts vs {len(labels)} labels"
        )
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.text_pair = text_pair

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]
        text_pair = self.text_pair[idx] if self.text_pair else None

        encoding = self.tokenizer(
            text,
            text_pair=text_pair,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Squeeze batch dimension from tokenizer output
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        token_type_ids = encoding.get("token_type_ids", None)
        if token_type_ids is not None:
            token_type_ids = token_type_ids.squeeze(0)

        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "labels": label,
        }


class SpanLabelingDataset(Dataset):
    """Token-level labeling dataset (NER, POS tagging, etc.).

    Args:
        texts: List of input text strings (can be pre-tokenized as List[List[str]]).
        label_sequences: List of label sequences (same length as tokens).
        tokenizer: HuggingFace tokenizer.
        max_length: Maximum sequence length.
        label2id: Dict mapping label strings to integer IDs.
    """

    def __init__(
        self,
        texts: List[str],
        label_sequences: List[List[str]],
        tokenizer,
        max_length: int = 512,
        label2id: Optional[Dict[str, int]] = None,
    ):
        assert len(texts) == len(label_sequences)
        self.texts = texts
        self.label_sequences = label_sequences
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label2id = label2id or self._build_label_vocab(label_sequences)

    def __len__(self) -> int:
        return len(self.texts)

    def _build_label_vocab(self, label_sequences) -> Dict[str, int]:
        all_labels = set()
        for seq in label_sequences:
            all_labels.update(seq)
        return {label: i for i, label in enumerate(sorted(all_labels))}

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Align labels with subword tokens
        word_ids = encoding.word_ids()
        labels = self.label_sequences[idx]
        aligned_labels = []

        for word_id in word_ids:
            if word_id is None:
                aligned_labels.append(-100)  # Ignored by CrossEntropyLoss
            else:
                label = labels[word_id] if word_id < len(labels) else "O"
                aligned_labels.append(self.label2id.get(label, 0))

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(aligned_labels, dtype=torch.long),
        }
