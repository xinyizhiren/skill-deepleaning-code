#!/usr/bin/env python3
"""CIFAR-10 Image Classification — 完整示例项目

展示如何使用标准 DL 项目模板来训练一个 CIFAR-10 分类器。
该项目完全遵循 dl-code-standards 规范。

Usage:
    python train.py                           # 使用默认配置
    python train.py --epochs 50 --lr 0.0005   # 覆盖超参
    python train.py --resume runs/xxx/checkpoints/latest.pt  # 断点续训
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision.transforms import v2

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import ExperimentConfig
from utils.logger import setup_logger
from utils.metrics import ExperimentTracker
from utils.checkpoint import save_checkpoint, load_checkpoint
from utils.seed import set_seed, get_env_info
from trainers.trainer import Trainer


# ============================================================================
# Model Definition
# ============================================================================

class CIFAR10CNN(nn.Module):
    """Simple CNN for CIFAR-10 classification.

    Architecture:
        Conv2d(3→32,3) → BN → ReLU → MaxPool(2)
        Conv2d(32→64,3) → BN → ReLU → MaxPool(2)
        Conv2d(64→128,3) → BN → ReLU → AdaptiveAvgPool
        Dropout → Linear(128, 10)

    Args:
        num_classes: Number of output classes (default 10 for CIFAR-10).
        dropout: Dropout probability before classifier head.
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32 → 16

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16 → 8

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input images of shape (B, 3, 32, 32).

        Returns:
            Logits of shape (B, num_classes). Softmax not applied.
        """
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ============================================================================
# Data Loading
# ============================================================================

def get_cifar10_dataloaders(cfg) -> tuple[DataLoader, DataLoader]:
    """Create CIFAR-10 train/val DataLoaders.

    Args:
        cfg: DataConfig instance.

    Returns:
        (train_loader, val_loader) tuple.
    """
    # Transforms
    train_transform = v2.Compose([
        v2.RandomCrop(32, padding=4),
        v2.RandomHorizontalFlip(p=0.5),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2470, 0.2435, 0.2616],
        ),
    ])

    val_transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2470, 0.2435, 0.2616],
        ),
    ])

    # Datasets
    train_dataset = torchvision.datasets.CIFAR10(
        root=cfg.data_dir, train=True, download=True, transform=train_transform,
    )
    val_dataset = torchvision.datasets.CIFAR10(
        root=cfg.data_dir, train=False, download=True, transform=val_transform,
    )

    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size * 2,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader


# ============================================================================
# Main
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="CIFAR-10 CNN Training (DL Code Standards Example)",
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint for resuming.",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    # ---- 1. Config ----
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.experiment_name:
        cfg.experiment_name = args.experiment_name
    if args.batch_size:
        cfg.training.batch_size = args.batch_size
    if args.lr:
        cfg.training.learning_rate = args.lr
    if args.epochs:
        cfg.training.num_epochs = args.epochs
    if args.device:
        cfg.device = args.device
    if cfg.device == "auto":
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"

    # Override config for CIFAR-10
    cfg.data.dataset_name = "cifar10"
    cfg.data.image_size = 32
    cfg.model.num_classes = 10

    # ---- 2. Reproducibility ----
    set_seed(cfg.seed, deterministic=False)

    # ---- 3. Logger & Tracker ----
    tracker = ExperimentTracker(
        experiment_name=cfg.experiment_name,
        output_dir=cfg.output_dir,
        use_tensorboard=True,
        config=cfg.to_dict(),
    )

    logger = setup_logger("train", log_dir=tracker.run_dir, level=logging.INFO)

    # Log environment info
    env_info = get_env_info()
    tracker.log_config({"environment": env_info})

    logger.info("=" * 60)
    logger.info(f"Experiment: {cfg.experiment_name}")
    logger.info(f"Run dir:    {tracker.run_dir}")
    logger.info(f"Device:     {cfg.device}")
    logger.info(f"PyTorch:    {env_info['pytorch_version']}")
    if cfg.device != "cpu":
        logger.info(f"GPU:        {env_info.get('gpu_0_name', 'N/A')}")
    logger.info("=" * 60)
    cfg.save(str(tracker.run_dir / "config.yaml"))

    # ---- 4. Device ----
    device = torch.device(cfg.device)

    # ---- 5. Data ----
    logger.info("Loading CIFAR-10 dataset...")
    train_loader, val_loader = get_cifar10_dataloaders(cfg)
    logger.info(
        f"Train: {len(train_loader.dataset)} samples, "
        f"Val: {len(val_loader.dataset)} samples"
    )

    # ---- 6. Model ----
    logger.info("Building model...")
    model = CIFAR10CNN(
        num_classes=cfg.model.num_classes,
        dropout=cfg.model.dropout,
    )
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {n_params:,}")

    # ---- 7. Loss, Optimizer, Scheduler ----
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.training.num_epochs,
    )

    # ---- 8. Trainer ----
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        cfg=cfg.training,
        tracker=tracker,
        checkpoint_dir=tracker.checkpoint_dir,
        scheduler=scheduler,
    )

    # ---- 9. Train ----
    try:
        trainer.fit(resume_from=args.resume)
    except KeyboardInterrupt:
        logger.info("Interrupted! Saving checkpoint...")
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=trainer.current_epoch,
            config=cfg.to_dict(),
            metrics={"interrupted": 1.0},
            checkpoint_dir=tracker.checkpoint_dir,
            scheduler=scheduler,
            scaler=trainer.scaler,
        )
    finally:
        tracker.close()

    logger.info("Done ✅")


if __name__ == "__main__":
    main()
