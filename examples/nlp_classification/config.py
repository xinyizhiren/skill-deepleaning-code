"""Configuration management using dataclass + YAML.

This is a minimal standalone version for the example project.
For the full template version, see ../../templates/project/config.py
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    name: str = "resnet18"
    pretrained_name: str = "bert-base-uncased"  # HF model name for NLP
    num_classes: int = 10
    pretrained: bool = True
    dropout: float = 0.0


@dataclass
class TrainConfig:
    batch_size: int = 128
    num_epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    gradient_accumulation_steps: int = 1
    use_amp: bool = True
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 10
    early_stopping_metric: str = "val/loss"
    save_every_n_epochs: int = 10
    keep_last_n_checkpoints: int = 3


@dataclass
class DataConfig:
    dataset_name: str = "cifar10"
    data_dir: str = "./data"
    num_workers: int = 4
    image_size: int = 224
    max_seq_length: int = 128  # NLP: max token sequence length
    use_augmentation: bool = True
    mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    experiment_name: str = "baseline"
    seed: int = 42
    output_dir: str = "./runs"
    device: str = "auto"
    tags: List[str] = field(default_factory=list)
    notes: str = ""

    def __post_init__(self):
        import torch
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @classmethod
    def from_yaml(cls, path: str) -> "ExperimentConfig":
        import yaml
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "ExperimentConfig":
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
        return asdict(self)

    def save(self, path: str):
        import yaml
        from pathlib import Path
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
