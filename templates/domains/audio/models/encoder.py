"""Audio Model — CNN and Transformer encoders for spectrograms.

Architectures:
- CNNEncoder: Lightweight CNN (5-10 layers) for mel spectrogram input
- Wav2Vec2Wrapper: HuggingFace Wav2Vec2/HuBERT wrapper for waveform input
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class CNNEncoder(nn.Module):
    """CNN encoder for mel spectrogram classification.

    Architecture (inspired by VGG-style):
        Conv2d(1→32) → BN → ReLU → MaxPool
        Conv2d(32→64) → BN → ReLU → MaxPool
        Conv2d(64→128) → BN → ReLU → MaxPool
        Conv2d(128→256) → BN → ReLU → AdaptiveAvgPool
        Dropout → Linear → num_classes

    Args:
        num_classes: Number of output classes.
        in_channels: Number of input channels (1 for mono).
        dropout: Dropout rate.
    """

    def __init__(
        self,
        num_classes: int = 10,
        in_channels: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Mel spectrogram of shape (B, 1, n_mels, time_frames).

        Returns:
            Logits of shape (B, num_classes).
        """
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class Wav2Vec2Wrapper(nn.Module):
    """Wav2Vec2 / HuBERT wrapper for audio classification.

    Args:
        pretrained_name: HF model name (e.g., "facebook/wav2vec2-base").
        num_classes: Number of output classes.
        freeze_feature_extractor: Freeze the CNN feature encoder.
        freeze_transformer: Freeze the transformer layers.
        dropout: Dropout on pooled output.

    Example:
        >>> model = Wav2Vec2Wrapper("facebook/wav2vec2-base", num_labels=2)
        >>> batch = {"input_values": waveform, "labels": labels}
        >>> outputs = model(**batch)
    """

    def __init__(
        self,
        pretrained_name: str = "facebook/wav2vec2-base",
        num_classes: int = 10,
        freeze_feature_extractor: bool = False,
        freeze_transformer: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()

        from transformers import AutoConfig, AutoModel

        config = AutoConfig.from_pretrained(pretrained_name)
        config.num_labels = num_classes

        self.backbone = AutoModel.from_pretrained(pretrained_name, config=config)
        self.hidden_size = config.hidden_size

        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, num_classes)

        # Loss
        self.loss_fn = nn.CrossEntropyLoss()

        # Freeze layers
        if freeze_feature_extractor:
            self.backbone.freeze_feature_encoder()
        if freeze_transformer:
            self.backbone.freeze_base_model()

        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            input_values: Raw waveform, shape (B, T).
            attention_mask: Optional attention mask.
            labels: Optional ground truth labels.

        Returns:
            Dict with "logits" and "loss".
        """
        outputs = self.backbone(
            input_values=input_values,
            attention_mask=attention_mask,
        )

        # Pool: mean over time dimension
        hidden = outputs.last_hidden_state
        pooled = hidden.mean(dim=1)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)

        result = {"logits": logits}

        if labels is not None:
            result["loss"] = self.loss_fn(logits, labels)

        return result
