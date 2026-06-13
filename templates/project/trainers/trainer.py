"""Standard training loop with AMP, gradient accumulation, and logging.

Pattern:
- Encapsulate all training logic in Trainer class
- train_epoch() / validate() methods separated
- Automatic handling of .train() / .eval() modes
- torch.no_grad() for validation
- tqdm for batch-level progress
- Checkpoint saving integrated
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler
from tqdm import tqdm
from pathlib import Path
from typing import Dict, Optional
import logging

from ..utils.checkpoint import save_checkpoint, load_checkpoint

logger = logging.getLogger(__name__)


class Trainer:
    """Standard training loop.

    Args:
        model: PyTorch model.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        criterion: Loss function.
        optimizer: Optimizer.
        cfg: TrainConfig instance.
        tracker: ExperimentTracker instance for metrics logging.
        checkpoint_dir: Directory for saving checkpoints.
        scheduler: Optional LR scheduler (stepped per epoch).
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        cfg,  # TrainConfig
        tracker,  # ExperimentTracker
        checkpoint_dir: Path,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.cfg = cfg
        self.tracker = tracker
        self.checkpoint_dir = Path(checkpoint_dir)

        # Determine device from model parameters
        self.device = next(model.parameters()).device

        # AMP
        self.scaler = GradScaler(enabled=cfg.use_amp)

        # Best metric tracking
        self.best_metric = 0.0
        self.best_epoch = -1
        self.current_epoch = 0

        # For early stopping
        self.epochs_without_improvement = 0

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch.

        Returns:
            Dict of average metrics, e.g., {"loss": 0.5, "acc": 0.85}.
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Train E{self.current_epoch + 1:03d}",
            leave=False,
        )

        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            # Forward with AMP
            with torch.cuda.amp.autocast(enabled=self.cfg.use_amp):
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss = loss / self.cfg.gradient_accumulation_steps

            # Backward
            self.scaler.scale(loss).backward()

            # Update step (with gradient accumulation)
            if (batch_idx + 1) % self.cfg.gradient_accumulation_steps == 0:
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.cfg.max_grad_norm,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            # Track metrics
            item_loss = loss.item() * self.cfg.gradient_accumulation_steps
            total_loss += item_loss
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)

            # Update progress bar
            avg_loss = total_loss / (batch_idx + 1)
            avg_acc = correct / total
            pbar.set_postfix({
                "loss": f"{avg_loss:.4f}",
                "acc": f"{avg_acc:.4f}",
            })

        return {
            "loss": total_loss / len(self.train_loader),
            "acc": correct / total,
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation.

        Returns:
            Dict of average metrics, e.g., {"loss": 0.6, "acc": 0.75}.
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(
            self.val_loader,
            desc=f"Val   E{self.current_epoch + 1:03d}",
            leave=False,
        )

        for inputs, targets in pbar:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)

            avg_loss = total_loss / (pbar.n / targets.size(0))
            pbar.set_postfix({
                "loss": f"{avg_loss:.4f}",
                "acc": f"{correct / total:.4f}",
            })

        return {
            "loss": total_loss / len(self.val_loader),
            "acc": correct / total,
        }

    def fit(self, resume_from: Optional[str] = None):
        """Run full training loop.

        Args:
            resume_from: Path to checkpoint to resume from.
        """
        start_epoch = 0

        # Resume from checkpoint
        if resume_from:
            ckpt = load_checkpoint(
                resume_from,
                self.model,
                self.optimizer,
                self.scheduler,
                self.scaler,
                device=self.device,
            )
            start_epoch = ckpt["epoch"] + 1
            self.best_metric = ckpt.get("metrics", {}).get("val/acc", 0.0)
            logger.info(f"Resumed training from epoch {start_epoch}")

        logger.info(
            f"Starting training: {self.cfg.num_epochs} epochs "
            f"(device={self.device}, AMP={self.cfg.use_amp}, "
            f"grad_accum={self.cfg.gradient_accumulation_steps})"
        )

        for epoch in range(start_epoch, self.cfg.num_epochs):
            self.current_epoch = epoch

            # Train
            train_metrics = self.train_epoch()
            self.tracker.log_metrics(train_metrics, step=epoch, phase="train")

            # Validate
            val_metrics = self.validate()
            self.tracker.log_metrics(val_metrics, step=epoch, phase="val")

            # Log learning rate
            lr = self.optimizer.param_groups[0]["lr"]
            self.tracker.log_metrics({"lr": lr}, step=epoch, phase="train")

            # Scheduler step
            if self.scheduler is not None:
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()

            # Epoch summary
            logger.info(
                f"Epoch {epoch + 1}/{self.cfg.num_epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics['acc']:.4f} | "
                f"LR: {lr:.6f} | "
                f"Best: {self.best_metric:.4f} @ epoch {self.best_epoch + 1}"
            )

            # Check if best
            is_best = val_metrics["acc"] > self.best_metric
            if is_best:
                self.best_metric = val_metrics["acc"]
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1

            # Save checkpoint
            should_save = (
                (epoch + 1) % self.cfg.save_every_n_epochs == 0
                or is_best
                or epoch == self.cfg.num_epochs - 1
            )
            if should_save:
                save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    config={},  # Will be filled by caller via tracker
                    metrics={**train_metrics, **val_metrics},
                    checkpoint_dir=self.checkpoint_dir,
                    is_best=is_best,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    keep_last_n=self.cfg.keep_last_n_checkpoints,
                )

            # Early stopping
            if (
                self.cfg.early_stopping_patience > 0
                and self.epochs_without_improvement >= self.cfg.early_stopping_patience
            ):
                logger.info(
                    f"Early stopping triggered after {epoch + 1} epochs "
                    f"(no improvement for {self.epochs_without_improvement} epochs)"
                )
                break

        # Training complete
        logger.info("=" * 60)
        logger.info("Training Complete!")
        logger.info(f"Best val/acc: {self.best_metric:.4f} @ epoch {self.best_epoch + 1}")
        logger.info(f"Checkpoint: {self.checkpoint_dir / 'best_model.pt'}")
        logger.info("=" * 60)
