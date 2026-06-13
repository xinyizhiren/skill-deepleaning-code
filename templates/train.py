#!/usr/bin/env python3
"""Training entry point — assemble components and run.

Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml --batch_size 64 --lr 0.0005
    python train.py --resume runs/xxx/checkpoints/latest.pt
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Add src to path (if running from project root)
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import ExperimentConfig
from utils.logger import setup_logger
from utils.metrics import ExperimentTracker
from utils.checkpoint import load_checkpoint, save_checkpoint
from data.dataset import ImageDataset, build_transforms
from models.model import build_model
from trainers.trainer import Trainer


def parse_args():
    """Parse command-line arguments (override config values)."""
    parser = argparse.ArgumentParser(
        description="Train a deep learning model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train.py --config configs/default.yaml
  python train.py --config configs/default.yaml --batch_size 64
  python train.py --resume runs/20260612_143000/checkpoints/latest.pt
        """,
    )
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to YAML config file."
    )
    # Convenient overrides
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from.")
    parser.add_argument("--device", type=str, default=None,
                       help="Force device (cuda:0, cpu, etc.).")
    return parser.parse_args()


def main():
    args = parse_args()

    # ---- 1. Load Configuration ----
    cfg = ExperimentConfig.from_yaml(args.config)

    # Apply CLI overrides
    if args.experiment_name is not None:
        cfg.experiment_name = args.experiment_name
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.lr is not None:
        cfg.training.learning_rate = args.lr
    if args.epochs is not None:
        cfg.training.num_epochs = args.epochs
    if args.device is not None:
        cfg.device = args.device

    # ---- 2. Setup Logging & Tracking ----
    tracker = ExperimentTracker(
        experiment_name=cfg.experiment_name,
        output_dir=cfg.output_dir,
        use_tensorboard=True,
        config=cfg.to_dict(),
    )
    logger = setup_logger("train", log_dir=tracker.run_dir)
    logger.info("=" * 60)
    logger.info(f"Experiment: {cfg.experiment_name}")
    logger.info(f"Run directory: {tracker.run_dir}")
    logger.info("=" * 60)
    cfg.print_summary()

    # Save resolved config to run directory
    cfg.save(str(tracker.run_dir / "config.yaml"))

    # ---- 3. Reproducibility ----
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # ---- 4. Device ----
    device = torch.device(cfg.device)
    logger.info(f"Using device: {device}")
    if device.type == "cuda":
        logger.info(
            f"GPU: {torch.cuda.get_device_name(0)} "
            f"({torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB)"
        )

    # ---- 5. Data ----
    logger.info("Loading data...")
    train_transform, val_transform = build_transforms(
        image_size=cfg.data.image_size,
        mean=cfg.data.mean,
        std=cfg.data.std,
        augment=cfg.data.use_augmentation,
    )
    # TODO: Replace with actual dataset loading
    # train_dataset = ImageDataset(train_paths, train_labels, transform=train_transform)
    # val_dataset = ImageDataset(val_paths, val_labels, transform=val_transform)
    # train_loader = DataLoader(train_dataset, batch_size=cfg.training.batch_size,
    #                           shuffle=True, num_workers=cfg.data.num_workers,
    #                           pin_memory=True, drop_last=True)
    # val_loader = DataLoader(val_dataset, batch_size=cfg.training.batch_size * 2,
    #                         shuffle=False, num_workers=cfg.data.num_workers,
    #                         pin_memory=True)

    # ---- 6. Model ----
    logger.info("Building model...")
    model = build_model(cfg.model)
    model = model.to(device)
    logger.info(
        f"Model: {cfg.model.name} "
        f"({sum(p.numel() for p in model.parameters()):,} parameters)"
    )

    # ---- 7. Loss, Optimizer, Scheduler ----
    criterion = nn.CrossEntropyLoss()

    if cfg.training.optimizer == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
    elif cfg.training.optimizer == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
        )
    elif cfg.training.optimizer == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=cfg.training.learning_rate,
            momentum=0.9,
            weight_decay=cfg.training.weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {cfg.training.optimizer}")

    scheduler = None
    if cfg.training.scheduler == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.training.num_epochs
        )
    elif cfg.training.scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=30, gamma=0.1
        )
    elif cfg.training.scheduler == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=5, factor=0.5
        )

    # ---- 8. Trainer ----
    trainer = Trainer(
        model=model,
        train_loader=None,  # TODO: train_loader
        val_loader=None,    # TODO: val_loader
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
        logger.info("Training interrupted by user. Saving checkpoint...")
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

    logger.info("Done.")


if __name__ == "__main__":
    main()
