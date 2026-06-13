"""Callback-based Trainer — flexible, extensible training loop.

This is the v2.0 Trainer that replaces the hardcoded v1.0 version.
All side-effects (checkpoint, early stopping, tensorboard, LR scheduling)
are implemented as Callbacks, making the core loop clean and extensible.

Pattern:
    - train_epoch() / validate() methods for the core ML logic
    - Callbacks handle all side-effects via hooks
    - Users inject domain-specific behavior by subclassing Callback
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler
from tqdm import tqdm
from pathlib import Path
from typing import Dict, Optional, List, Any
import logging

from .callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    LRSchedulerCallback,
    ConsoleLogger,
    NanMonitor,
)

logger = logging.getLogger(__name__)


class Trainer:
    """Standard training loop with Callback-based extensibility.

    Args:
        model: PyTorch model (already moved to device).
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        criterion: Loss function.
        optimizer: Optimizer.
        cfg: TrainConfig instance.
        tracker: ExperimentTracker instance (optional, for metrics).
        checkpoint_dir: Directory for checkpoints (used by default callbacks).
        scheduler: Optional LR scheduler.
        callbacks: List of Callback instances. If None, default callbacks are used.
            Pass an empty list `[]` for no callbacks at all.

    Usage:
        # Minimal (default callbacks handle checkpoint + early stopping + console logging)
        trainer = Trainer(model, train_loader, val_loader, criterion, optimizer, cfg)

        # Custom callbacks (GAN training)
        trainer = Trainer(
            ...,
            callbacks=[
                ModelCheckpoint(ckpt_dir, monitor="val/loss", mode="min"),
                ConsoleLogger(),
                GenerateSamples(every_n_epochs=5, output_dir=output_dir),
            ],
        )
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        cfg,  # TrainConfig
        tracker=None,  # ExperimentTracker (optional)
        checkpoint_dir: Optional[Path] = None,
        scheduler=None,
        callbacks: Optional[List[Callback]] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler  # kept for backward compat (use LRSchedulerCallback)
        self.cfg = cfg
        self.tracker = tracker
        self.checkpoint_dir = (
            Path(checkpoint_dir) if checkpoint_dir else Path("./checkpoints")
        )

        # Determine device from model
        self.device = next(model.parameters()).device

        # AMP
        self.scaler = GradScaler(enabled=getattr(cfg, "use_amp", True))

        # State
        self.current_epoch: int = 0
        self.best_metric: float = 0.0
        self.best_epoch: int = -1

        # Callbacks
        if callbacks is None:
            self.callbacks = self._default_callbacks()
        else:
            self.callbacks = callbacks

    def _default_callbacks(self) -> List[Callback]:
        """Build the default set of callbacks (v1.0 compatible behavior)."""
        cb = [
            ConsoleLogger(),
            ModelCheckpoint(
                checkpoint_dir=self.checkpoint_dir,
                monitor="val/acc",
                mode="max",
                save_every_n_epochs=getattr(
                    self.cfg, "save_every_n_epochs", 10
                ),
                keep_last_n=getattr(
                    self.cfg, "keep_last_n_checkpoints", 3
                ),
            ),
        ]

        if hasattr(self.cfg, "early_stopping_patience") and self.cfg.early_stopping_patience > 0:
            cb.append(
                EarlyStopping(
                    monitor=getattr(
                        self.cfg, "early_stopping_metric", "val/loss"
                    ),
                    patience=self.cfg.early_stopping_patience,
                    mode="min"
                    if "loss" in getattr(self.cfg, "early_stopping_metric", "val/loss")
                    else "max",
                )
            )

        if self.scheduler is not None:
            cb.append(LRSchedulerCallback(self.scheduler))

        # Add NaN monitor for safety
        cb.append(NanMonitor(mode="warn_only"))

        return cb

    # ---- Callback dispatch ----

    def _call_callbacks(self, method: str, **kwargs):
        """Safely call a method on all callbacks that implement it."""
        for cb in self.callbacks:
            fn = getattr(cb, method, None)
            if fn is not None:
                fn(self, **kwargs)

    # ---- Core training logic ----

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch. Returns dict of average metrics."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        use_amp = getattr(self.cfg, "use_amp", True)
        grad_accum = max(1, getattr(self.cfg, "gradient_accumulation_steps", 1))

        pbar = tqdm(
            self.train_loader,
            desc=f"Train E{self.current_epoch + 1:03d}",
            leave=False,
        )

        for batch_idx, batch in enumerate(pbar):
            # Unpack batch (support both (inputs, targets) and dict batches)
            if isinstance(batch, (tuple, list)):
                inputs, targets = batch[0], batch[1]
            elif isinstance(batch, dict):
                inputs, targets = batch, batch.get("labels", batch.get("targets"))
            else:
                raise TypeError(f"Unsupported batch type: {type(batch)}")

            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            self._call_callbacks("on_batch_begin", batch_idx=batch_idx, batch=(inputs, targets))

            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                loss = loss / grad_accum

            self.scaler.scale(loss).backward()

            if (batch_idx + 1) % grad_accum == 0:
                self.scaler.unscale_(self.optimizer)
                max_norm = getattr(self.cfg, "max_grad_norm", 1.0)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            item_loss = loss.item() * grad_accum
            total_loss += item_loss
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)

            pbar.set_postfix({
                "loss": f"{total_loss / (batch_idx + 1):.4f}",
                "acc": f"{correct / total:.4f}",
            })

            self._call_callbacks(
                "on_batch_end", batch_idx=batch_idx, loss=item_loss,
            )

        return {
            "loss": total_loss / len(self.train_loader),
            "acc": correct / total,
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation. Returns dict of average metrics."""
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

            pbar.set_postfix({
                "loss": f"{total_loss / (pbar.n / targets.size(0)):.4f}",
                "acc": f"{correct / total:.4f}",
            })

        return {
            "loss": total_loss / len(self.val_loader),
            "acc": correct / total,
        }

    # ---- Fit ----

    def fit(self, resume_from: Optional[str] = None):
        """Run full training loop.

        Args:
            resume_from: Path to checkpoint to resume from.
        """
        start_epoch = 0

        if resume_from:
            start_epoch = self._resume(resume_from)

        self._call_callbacks("on_train_begin")

        for epoch in range(start_epoch, self.cfg.num_epochs):
            self.current_epoch = epoch

            self._call_callbacks("on_epoch_begin", epoch=epoch)

            # Train
            train_metrics = self.train_epoch()
            if self.tracker:
                self.tracker.log_metrics(train_metrics, step=epoch, phase="train")

            # Validate
            val_metrics = self.validate()
            if self.tracker:
                self.tracker.log_metrics(val_metrics, step=epoch, phase="val")

            # Log learning rate
            lr = self.optimizer.param_groups[0]["lr"]
            if self.tracker:
                self.tracker.log_metrics({"lr": lr}, step=epoch, phase="train")

            # Merge metrics
            all_metrics = {
                **{f"train/{k}": v for k, v in train_metrics.items()},
                **{f"val/{k}": v for k, v in val_metrics.items()},
                "lr": lr,
            }

            self._call_callbacks(
                "on_epoch_end", epoch=epoch, metrics=all_metrics,
            )

            # Check early stopping
            should_stop = any(
                getattr(cb, "should_stop", False) for cb in self.callbacks
            )
            if should_stop:
                break

        self._call_callbacks("on_train_end")

    def _resume(self, resume_from: str) -> int:
        """Resume from checkpoint. Returns start_epoch."""
        from ...utils.checkpoint import load_checkpoint

        ckpt = load_checkpoint(
            resume_from,
            self.model,
            self.optimizer,
            self.scheduler,
            self.scaler,
            device=self.device,
        )
        prev_metrics = ckpt.get("metrics", {})
        self.best_metric = prev_metrics.get("val/acc", 0.0)
        logger.info(
            f"Resumed from epoch {ckpt['epoch'] + 1} "
            f"(best val/acc={self.best_metric:.4f})"
        )
        return ckpt["epoch"] + 1
