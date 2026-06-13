"""Checkpoint management for the example project."""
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
    scheduler=None,
    scaler=None,
    keep_last_n: int = 3,
):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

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

    path = checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pt"
    torch.save(checkpoint, path)
    logger.info(f"Checkpoint saved: {path}")

    # Cleanup old
    periodic = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pt"), key=lambda p: p.stat().st_mtime)
    for old in periodic[:-keep_last_n]:
        old.unlink()

    torch.save(checkpoint, checkpoint_dir / "latest.pt")

    if is_best:
        torch.save(checkpoint, checkpoint_dir / "best_model.pt")
        logger.info(f"Best model saved (epoch={epoch})")


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer=None,
    scheduler=None,
    scaler=None,
    device: str = "cpu",
) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)

    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    logger.info(f"Checkpoint loaded: {path} (epoch={checkpoint.get('epoch', '?')})")
    return checkpoint
