"""Pytest fixtures for DL code testing.

Provides minimal fixtures that work without real datasets.
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass
from pathlib import Path
import tempfile
import numpy as np


# ---- Config Fixtures ----

@dataclass
class DummyTrainConfig:
    batch_size: int = 4
    num_epochs: int = 2
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    optimizer: str = "adamw"
    scheduler: str = "none"
    gradient_accumulation_steps: int = 1
    use_amp: bool = False  # Disable AMP in tests for simplicity
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 0  # Disable early stopping
    early_stopping_metric: str = "val/loss"
    save_every_n_epochs: int = 10
    keep_last_n_checkpoints: int = 3


@pytest.fixture
def dummy_config():
    """Minimal training config for testing."""
    return DummyTrainConfig()


# ---- Model Fixtures ----

class TinyModel(nn.Module):
    """Tiny CNN for testing — overfits on 10 samples."""
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input: (B, 3, H, W) -> Output: (B, num_classes)"""
        x = self.conv(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


@pytest.fixture
def tiny_model():
    """A tiny CNN model for testing."""
    return TinyModel(num_classes=2)


class LinearModel(nn.Module):
    """Linear model for testing optimizer behavior."""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


@pytest.fixture
def linear_model():
    return LinearModel()


# ---- Data Fixtures ----

class DummyDataset(Dataset):
    """Dataset of random images and labels."""
    def __init__(self, num_samples: int = 20, num_classes: int = 2, image_size: int = 8):
        self.data = torch.randn(num_samples, 3, image_size, image_size)
        self.labels = torch.randint(0, num_classes, (num_samples,))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


@pytest.fixture
def dummy_dataset():
    return DummyDataset(num_samples=20)


@pytest.fixture
def dummy_dataloader(dummy_dataset):
    return DataLoader(dummy_dataset, batch_size=4, shuffle=False)


# ---- Temporary Directories ----

@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


# ---- Checkpoint Fixtures ----

@pytest.fixture
def dummy_checkpoint(tiny_model, tmp_dir):
    """Create a dummy checkpoint file."""
    ckpt_path = tmp_dir / "test_checkpoint.pt"
    checkpoint = {
        "epoch": 0,
        "model_state_dict": tiny_model.state_dict(),
        "optimizer_state_dict": None,
        "config": {"experiment_name": "test"},
        "metrics": {"train/loss": 0.5, "val/acc": 0.8},
    }
    torch.save(checkpoint, ckpt_path)
    return ckpt_path


@pytest.fixture
def random_seed():
    """Set all random seeds for reproducibility in tests."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
