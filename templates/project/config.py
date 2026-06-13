"""Configuration management using dataclass + YAML.

Provides a standard way to define, load, save, and override experiment configuration.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    name: str = "resnet18"
    num_classes: int = 10
    pretrained: bool = True
    dropout: float = 0.0
    # Add custom model params below
    # hidden_dim: int = 512


@dataclass
class TrainConfig:
    """Training hyperparameters and strategy."""

    # Optimization
    batch_size: int = 128
    num_epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    optimizer: str = "adamw"  # "adam", "adamw", "sgd"
    scheduler: str = "cosine"  # "cosine", "step", "plateau", "none"

    # Advanced training
    gradient_accumulation_steps: int = 1
    use_amp: bool = True  # Automatic Mixed Precision (FP16)
    max_grad_norm: float = 1.0  # Gradient clipping

    # Early stopping
    early_stopping_patience: int = 10
    early_stopping_metric: str = "val/loss"  # "val/loss" or "val/acc"

    # Checkpoint
    save_every_n_epochs: int = 10  # Save periodic checkpoint every N epochs
    keep_last_n_checkpoints: int = 3  # Only keep last N periodic checkpoints


@dataclass
class DataConfig:
    """Data pipeline configuration."""

    dataset_name: str = "cifar10"
    data_dir: str = "./data"
    num_workers: int = 4
    image_size: int = 224
    # Augmentation
    use_augmentation: bool = True
    # Normalization (ImageNet defaults)
    mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


@dataclass
class ExperimentConfig:
    """Master configuration aggregating all sub-configs.

    Usage:
        # Load from YAML
        cfg = ExperimentConfig.from_yaml("configs/default.yaml")

        # Override from command line
        cfg.training.batch_size = args.batch_size

        # Save for reproducibility
        cfg.save("runs/exp_001/config.yaml")
    """

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)

    # Experiment metadata
    experiment_name: str = "baseline"
    seed: int = 42
    output_dir: str = "./runs"
    device: str = "cuda"  # "cuda", "cpu", or "auto"
    tags: List[str] = field(default_factory=list)
    notes: str = ""

    def __post_init__(self):
        """Auto-detect device."""
        import torch
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        """Load configuration from a YAML file, overriding defaults.

        The YAML file only needs to specify values that differ from defaults.
        """
        import yaml

        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}

        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "ExperimentConfig":
        """Create config from a flat or nested dict."""
        # Extract sub-configs
        model_data = data.pop("model", {})
        training_data = data.pop("training", {})
        data_data = data.pop("data", {})

        return cls(
            model=ModelConfig(**model_data) if model_data else ModelConfig(),
            training=TrainConfig(**training_data) if training_data else TrainConfig(),
            data=DataConfig(**data_data) if data_data else DataConfig(),
            **{k: v for k, v in data.items() if k in cls.__dataclass_fields__},
        )

    def to_dict(self) -> dict:
        """Convert entire config tree to a flat dict for serialization."""
        return asdict(self)

    def save(self, path: str):
        """Save configuration to YAML file."""
        import yaml
        from pathlib import Path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

        logger.info(f"Config saved to {path}")

    def print_summary(self):
        """Print configuration summary in a readable table format."""
        d = self.to_dict()

        def flatten(prefix, obj):
            items = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    new_prefix = f"{prefix}.{k}" if prefix else k
                    items.extend(flatten(new_prefix, v))
            elif isinstance(obj, list):
                items.append((prefix, str(obj)))
            else:
                items.append((prefix, str(obj)))
            return items

        flat = flatten("", d)
        max_key_len = max(len(k) for k, _ in flat)

        print("=" * 60)
        print(f"Experiment: {self.experiment_name}")
        print("=" * 60)
        for key, value in flat:
            print(f"  {key:<{max_key_len}}  {value}")
        print("=" * 60)
