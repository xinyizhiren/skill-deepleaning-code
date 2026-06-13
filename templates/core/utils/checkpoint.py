"""Checkpoint management — standardize save/load for training.

Checkpoint format (single .pt file containing dict):
    {
        "epoch": int,
        "model_state_dict": OrderedDict,
        "optimizer_state_dict": dict,
        "scheduler_state_dict": dict (optional),
        "scaler_state_dict": dict (optional, for AMP),
        "config": dict,
        "metrics": dict,
    }

Directory structure:
    checkpoints/
    ├── checkpoint_epoch_000.pt  (periodic, kept for last N)
    ├── checkpoint_epoch_050.pt
    ├── latest.pt                (always most recent)
    └── best_model.pt            (best metric so far)
"""

import torch
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: Dict[str, Any],
    metrics: Dict[str, float],
    checkpoint_dir: Path,
    is_best: bool = False,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    keep_last_n: int = 3,
):
    """Save a training checkpoint.

    Args:
        model: Model instance.
        optimizer: Optimizer instance.
        epoch: Current epoch (0-indexed).
        config: Full experiment config as dict.
        metrics: Dict of current metrics.
        checkpoint_dir: Target directory.
        is_best: Save as best_model.pt.
        scheduler: Optional LR scheduler.
        scaler: Optional AMP GradScaler.
        keep_last_n: Number of periodic checkpoints to keep (0 = keep all).
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Build checkpoint dict
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "metrics": metrics,
    }

    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()

    # 1. Save periodic checkpoint
    filename = f"checkpoint_epoch_{epoch:03d}.pt"
    path = checkpoint_dir / filename
    torch.save(checkpoint, path)
    logger.info(f"Checkpoint saved: {path}")

    # Cleanup old periodic checkpoints
    if keep_last_n > 0:
        _cleanup_old_checkpoints(checkpoint_dir, keep=keep_last_n)

    # 2. Update latest.pt
    latest_path = checkpoint_dir / "latest.pt"
    torch.save(checkpoint, latest_path)

    # 3. Save best model
    if is_best:
        best_path = checkpoint_dir / "best_model.pt"
        torch.save(checkpoint, best_path)
        logger.info(
            f"🏆 Best model saved: {best_path} "
            f"(epoch={epoch}, metrics={_format_metrics(metrics)})"
        )


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Load checkpoint and restore model/optimizer/scheduler state.

    Args:
        path: Path to .pt checkpoint file.
        model: Model to load weights into.
        optimizer: Optional optimizer to restore.
        scheduler: Optional scheduler to restore.
        scaler: Optional GradScaler to restore.
        device: Device for loading.

    Returns:
        The full checkpoint dict.

    Raises:
        FileNotFoundError: If checkpoint doesn't exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)

    # Restore model
    missing, unexpected = model.load_state_dict(
        checkpoint["model_state_dict"], strict=False
    )
    if missing:
        logger.warning(f"Missing keys in state_dict: {missing}")
    if unexpected:
        logger.warning(f"Unexpected keys in state_dict: {unexpected}")

    # Restore optimizer
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Restore scheduler
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    # Restore scaler
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    logger.info(
        f"Checkpoint loaded: {path} "
        f"(epoch={checkpoint.get('epoch', '?')}, "
        f"metrics={_format_metrics(checkpoint.get('metrics', {}))})"
    )
    return checkpoint


def _format_metrics(metrics: Dict[str, float]) -> str:
    """Format metrics dict for logging. E.g., {'val/loss': 0.5} -> 'val/loss=0.5000'."""
    if not metrics:
        return "none"
    return ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())


def _cleanup_old_checkpoints(checkpoint_dir: Path, keep: int):
    """Remove old periodic checkpoints, keeping only the `keep` most recent.
    Does NOT touch latest.pt or best_model.pt.
    """
    periodic = sorted(
        checkpoint_dir.glob("checkpoint_epoch_*.pt"),
        key=lambda p: p.stat().st_mtime,
    )
    for old in periodic[:-keep]:
        old.unlink()
        logger.debug(f"Removed old checkpoint: {old}")
