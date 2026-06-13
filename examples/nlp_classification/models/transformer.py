"""NLP Model — HuggingFace Transformer wrapper.

Standardized wrapper that works with the Trainer and Evaluator.
Supports classification, regression, and token-level tasks.

Usage:
    model = TransformerClassifier(
        pretrained_name="bert-base-uncased",
        num_labels=2,
        dropout=0.1,
    )
    outputs = model(input_ids, attention_mask, token_type_ids)
    loss = outputs["loss"]  # Only if labels provided
    logits = outputs["logits"]
"""

import torch
import torch.nn as nn
from typing import Optional, Dict


class TransformerClassifier(nn.Module):
    """HuggingFace Transformer for text classification.

    Args:
        pretrained_name: HF model name (e.g., "bert-base-uncased",
            "roberta-base", "distilbert-base-uncased").
        num_labels: Number of output classes.
        dropout: Dropout probability applied to the pooled output.
        freeze_backbone: If True, freeze the transformer backbone.
        problem_type: "single_label_classification", "multi_label_classification",
            or "regression".

    Example:
        >>> model = TransformerClassifier("bert-base-uncased", num_labels=2)
        >>> batch = {"input_ids": ..., "attention_mask": ..., "labels": ...}
        >>> outputs = model(**batch)
        >>> print(outputs["logits"].shape)   # (B, 2)
        >>> print(outputs["loss"].item())    # Cross-entropy
    """

    def __init__(
        self,
        pretrained_name: str = "bert-base-uncased",
        num_labels: int = 2,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
        problem_type: str = "single_label_classification",
    ):
        super().__init__()

        from transformers import AutoConfig, AutoModel

        self.pretrained_name = pretrained_name
        self.num_labels = num_labels
        self.problem_type = problem_type

        config = AutoConfig.from_pretrained(pretrained_name)
        config.num_labels = num_labels
        config.hidden_dropout_prob = dropout
        config.attention_probs_dropout_prob = dropout

        self.backbone = AutoModel.from_pretrained(pretrained_name, config=config)
        self.hidden_size = config.hidden_size

        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, num_labels)

        # Loss function
        if problem_type == "regression":
            self.loss_fn = nn.MSELoss()
        elif problem_type == "multi_label_classification":
            self.loss_fn = nn.BCEWithLogitsLoss()
        else:
            self.loss_fn = nn.CrossEntropyLoss()

        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Initialize classifier
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            input_ids: Token IDs, shape (B, L).
            attention_mask: Attention mask, shape (B, L).
            token_type_ids: Segment IDs, shape (B, L). Optional.
            labels: Ground-truth labels, shape (B,). Optional.

        Returns:
            Dict with "logits" (B, num_labels) and "loss" (scalar, if labels given).
        """
        backbone_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            backbone_inputs["token_type_ids"] = token_type_ids

        outputs = self.backbone(**backbone_inputs)
        pooled = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)

        result = {"logits": logits}

        if labels is not None:
            if self.problem_type == "regression":
                labels = labels.float()
            result["loss"] = self.loss_fn(logits, labels)

        return result

    @property
    def device(self):
        return next(self.parameters()).device
