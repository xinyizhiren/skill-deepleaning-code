"""Model definition template.

Pattern:
- Inherit from nn.Module
- Group layers into semantic blocks (features, classifier, etc.)
- forward() MUST have docstring with input/output shapes
- Use named parameters (no hardcoded numbers in layer definitions)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CNNClassifier(nn.Module):
    """Simple CNN for image classification (CIFAR-10 size inputs).

    Architecture:
        - Conv2d(in_channels=3, out_channels=64, kernel_size=3) → BN → ReLU → MaxPool
        - Conv2d(64, 128, 3) → BN → ReLU → MaxPool
        - Conv2d(128, 256, 3) → BN → ReLU → AdaptiveAvgPool
        - Dropout → Linear(256, num_classes)

    Args:
        num_classes: Number of output classes.
        dropout: Dropout rate before classifier.
        in_channels: Number of input channels (3 for RGB).
    """

    def __init__(
        self,
        num_classes: int = 10,
        dropout: float = 0.2,
        in_channels: int = 3,
    ):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize convolutional and linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input image tensor of shape (B, C, H, W).

        Returns:
            Logits tensor of shape (B, num_classes). No softmax applied.
        """
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)  # (B, 256, 1, 1) -> (B, 256)
        x = self.classifier(x)
        return x


def build_model(cfg) -> nn.Module:
    """Factory function: build model from config.

    Args:
        cfg: ModelConfig instance.

    Returns:
        Instantiated model.

    Raises:
        ValueError: If model name is not recognized.
    """
    model_registry = {
        "cnn": CNNClassifier,
        # Add more models here:
        # "resnet18": lambda c: torchvision.models.resnet18(pretrained=c.pretrained, num_classes=c.num_classes),
    }

    if cfg.name not in model_registry:
        raise ValueError(
            f"Unknown model: {cfg.name}. Available: {list(model_registry.keys())}"
        )

    return model_registry[cfg.name](
        num_classes=cfg.num_classes,
    )
