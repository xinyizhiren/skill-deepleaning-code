"""Callback system — decouple training hooks from the Trainer core.

Design Pattern:
    Each Callback implements hooks that the Trainer calls at specific points.
    This allows users to inject custom behavior (early stopping, checkpointing,
    sample generation, NaN monitoring, etc.) without modifying the Trainer class.

    Keras-style interface:
        on_train_begin / on_train_end
        on_epoch_begin / on_epoch_end
        on_batch_begin / on_batch_end

Usage:
    # Use built-in callbacks
    trainer = Trainer(
        ...,
        callbacks=[
            EarlyStopping(patience=10, monitor="val/loss"),
            ModelCheckpoint(ckpt_dir, monitor="val/acc", mode="max"),
            TensorBoardCallback(tracker.writer),
        ],
    )

    # Custom callback
    class LogGradients(Callback):
        def on_batch_end(self, trainer, batch_idx, loss):
            if batch_idx % 100 == 0:
                total_norm = 0
                for p in trainer.model.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.norm().item() ** 2
                logger.info(f"Grad norm: {total_norm ** 0.5:.4f}")
"""

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ============================================================================
# Base Callback
# ============================================================================

class Callback:
    """Base callback class. Override any method you need.

    All methods are optional — the Trainer calls them if they exist.
    The default implementations are no-ops.
    """

    def on_train_begin(self, trainer: "Trainer"):
        """Called once at the very start of training."""
        pass

    def on_train_end(self, trainer: "Trainer"):
        """Called once at the very end of training (including after early stop)."""
        pass

    def on_epoch_begin(self, trainer: "Trainer", epoch: int):
        """Called at the start of each epoch."""
        pass

    def on_epoch_end(self, trainer: "Trainer", epoch: int, metrics: Dict[str, float]):
        """Called at the end of each epoch, after validation.

        Args:
            trainer: Trainer instance.
            epoch: Current epoch (0-indexed).
            metrics: Dict of phase/metric_name -> value for this epoch.
        """
        pass

    def on_batch_begin(self, trainer: "Trainer", batch_idx: int, batch: Any):
        """Called before processing each batch.

        Args:
            trainer: Trainer instance.
            batch_idx: Batch index within the epoch.
            batch: The (inputs, targets) tuple.
        """
        pass

    def on_batch_end(
        self, trainer: "Trainer", batch_idx: int, loss: float
    ):
        """Called after processing each batch.

        Args:
            trainer: Trainer instance.
            batch_idx: Batch index within the epoch.
            loss: Scalar loss value for this batch.
        """
        pass


# ============================================================================
# Built-in Callbacks
# ============================================================================

class EarlyStopping(Callback):
    """Stop training when a monitored metric stops improving.

    Args:
        monitor: Metric name to watch (e.g., "val/loss", "val/acc").
        patience: Number of epochs with no improvement before stopping.
        min_delta: Minimum change to qualify as improvement.
        mode: "min" (lower is better) or "max" (higher is better).
        verbose: Log when early stopping triggers.
    """

    def __init__(
        self,
        monitor: str = "val/loss",
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "min",
        verbose: bool = True,
    ):
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose

        self.best_score: Optional[float] = None
        self.best_epoch: int = -1
        self.epochs_without_improvement: int = 0
        self.should_stop: bool = False

    def on_train_begin(self, trainer: "Trainer"):
        self.should_stop = False
        self.epochs_without_improvement = 0

    def on_epoch_end(self, trainer: "Trainer", epoch: int, metrics: Dict[str, float]):
        if self.monitor not in metrics:
            logger.warning(
                f"EarlyStopping: monitor '{self.monitor}' not in metrics. "
                f"Available: {list(metrics.keys())}"
            )
            return

        current = metrics[self.monitor]
        is_better = self._is_better(current)

        if is_better:
            self.best_score = current
            self.best_epoch = epoch
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

        if self.epochs_without_improvement >= self.patience:
            self.should_stop = True
            if self.verbose:
                logger.info(
                    f"EarlyStopping: stopped at epoch {epoch + 1} "
                    f"(best {self.monitor}={self.best_score:.4f} @ epoch {self.best_epoch + 1})"
                )

    def _is_better(self, current: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return current < self.best_score - self.min_delta
        else:
            return current > self.best_score + self.min_delta


class ModelCheckpoint(Callback):
    """Save model checkpoints during training.

    Saves:
        - Periodic checkpoints every `save_every_n_epochs`
        - Best checkpoint based on `monitor` metric
        - Latest checkpoint (always updated)
        - Final checkpoint at training end

    Args:
        checkpoint_dir: Directory for checkpoint files.
        monitor: Metric to determine "best" checkpoint.
        mode: "min" or "max".
        save_every_n_epochs: Save periodic checkpoint every N epochs.
        keep_last_n: Number of periodic checkpoints to retain.
        save_best: Save best_model.pt.
        save_latest: Save latest.pt.
    """

    def __init__(
        self,
        checkpoint_dir: Path,
        monitor: str = "val/acc",
        mode: str = "max",
        save_every_n_epochs: int = 10,
        keep_last_n: int = 3,
        save_best: bool = True,
        save_latest: bool = True,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode
        self.save_every_n_epochs = save_every_n_epochs
        self.keep_last_n = keep_last_n
        self.save_best = save_best
        self.save_latest = save_latest

        self.best_score: Optional[float] = None
        self.best_epoch: int = -1

    def on_epoch_end(self, trainer: "Trainer", epoch: int, metrics: Dict[str, float]):
        # Build checkpoint
        checkpoint = self._build_checkpoint(trainer, epoch, metrics)
        is_save_periodic = (epoch + 1) % self.save_every_n_epochs == 0

        # Determine if this is best
        is_best = False
        if self.monitor in metrics:
            current = metrics[self.monitor]
            if self.best_score is None:
                is_best = True
                self.best_score = current
            elif self.mode == "max" and current > self.best_score:
                is_best = True
                self.best_score = current
            elif self.mode == "min" and current < self.best_score:
                is_best = True
                self.best_score = current

        # Save periodic
        if is_save_periodic:
            path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pt"
            torch.save(checkpoint, path)
            logger.debug(f"Periodic checkpoint saved: {path}")
            self._cleanup_old()

        # Save best
        if is_best and self.save_best:
            path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, path)
            self.best_epoch = epoch
            logger.info(f"Best model saved: {path} ({self.monitor}={self.best_score:.4f})")

        # Save latest
        if self.save_latest:
            path = self.checkpoint_dir / "latest.pt"
            torch.save(checkpoint, path)

    def on_train_end(self, trainer: "Trainer"):
        # Final save
        checkpoint = self._build_checkpoint(
            trainer, trainer.current_epoch, {}
        )
        path = self.checkpoint_dir / "final_model.pt"
        torch.save(checkpoint, path)
        logger.info(f"Final model saved: {path}")

    def _build_checkpoint(
        self, trainer: "Trainer", epoch: int, metrics: Dict[str, float]
    ) -> dict:
        return {
            "epoch": epoch,
            "model_state_dict": trainer.model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "config": getattr(trainer, "config_dict", {}),
            "metrics": metrics,
        }

    def _cleanup_old(self):
        """Remove old periodic checkpoints beyond keep_last_n."""
        periodic = sorted(
            self.checkpoint_dir.glob("checkpoint_epoch_*.pt"),
            key=lambda p: p.stat().st_mtime,
        )
        for old in periodic[: -self.keep_last_n]:
            old.unlink()


class LRSchedulerCallback(Callback):
    """Step the LR scheduler at the end of each epoch.

    Handles ReduceLROnPlateau (needs metric) vs standard schedulers.
    """

    def __init__(self, scheduler, monitor: str = "val/loss"):
        self.scheduler = scheduler
        self.monitor = monitor

    def on_epoch_end(self, trainer: "Trainer", epoch: int, metrics: Dict[str, float]):
        if self.scheduler is None:
            return

        if isinstance(
            self.scheduler,
            torch.optim.lr_scheduler.ReduceLROnPlateau,
        ):
            if self.monitor in metrics:
                self.scheduler.step(metrics[self.monitor])
        else:
            self.scheduler.step()


class TensorBoardCallback(Callback):
    """Log scalar metrics and histograms to TensorBoard."""

    def __init__(self, writer, log_histogram_every: int = 0):
        self.writer = writer
        self.log_histogram_every = log_histogram_every

    def on_epoch_end(self, trainer: "Trainer", epoch: int, metrics: Dict[str, float]):
        if self.writer is None:
            return
        for name, value in metrics.items():
            self.writer.add_scalar(name, value, epoch)

    def on_epoch_begin(self, trainer: "Trainer", epoch: int):
        if (
            self.writer is not None
            and self.log_histogram_every > 0
            and epoch % self.log_histogram_every == 0
        ):
            for name, param in trainer.model.named_parameters():
                self.writer.add_histogram(f"weights/{name}", param, epoch)
                if param.grad is not None:
                    self.writer.add_histogram(
                        f"gradients/{name}", param.grad, epoch
                    )


class NanMonitor(Callback):
    """Detect NaN/Inf in loss or gradients and handle gracefully.

    Options:
        - abort: Stop training immediately (default)
        - skip: Skip the batch (sets loss to 0)
        - warn_only: Log warning but continue
    """

    def __init__(self, mode: str = "abort", check_gradients: bool = True):
        self.mode = mode
        self.check_gradients = check_gradients
        self.nan_count = 0

    def on_batch_end(self, trainer: "Trainer", batch_idx: int, loss: float):
        is_nan = math.isnan(loss) or math.isinf(loss)
        if not is_nan and self.check_gradients:
            # Check gradients
            for p in trainer.model.parameters():
                if p.grad is not None and (
                    torch.isnan(p.grad).any() or torch.isinf(p.grad).any()
                ):
                    is_nan = True
                    break

        if is_nan:
            self.nan_count += 1
            if self.mode == "abort":
                raise RuntimeError(
                    f"NaN/Inf detected at batch {batch_idx} "
                    f"(total NaN events: {self.nan_count}). Training aborted."
                )
            elif self.mode == "warn_only":
                logger.warning(
                    f"NaN/Inf detected at batch {batch_idx} "
                    f"(total: {self.nan_count})"
                )
            # "skip" mode: the batch is already processed, just don't crash


class GenerateSamples(Callback):
    """Generate and log sample outputs during training.

    Useful for GANs, autoencoders, diffusion models, etc.
    Override `generate` in a subclass to customize.

    Args:
        every_n_epochs: Generate samples every N epochs.
        output_dir: Where to save generated samples.
        num_samples: Number of samples to generate.
    """

    def __init__(
        self,
        every_n_epochs: int = 5,
        output_dir: Optional[Path] = None,
        num_samples: int = 8,
    ):
        self.every_n_epochs = every_n_epochs
        self.output_dir = Path(output_dir) if output_dir else None
        self.num_samples = num_samples

    def on_epoch_end(self, trainer: "Trainer", epoch: int, metrics: Dict[str, float]):
        if (epoch + 1) % self.every_n_epochs != 0:
            return

        try:
            samples = self.generate(trainer, self.num_samples)
            if samples is not None and self.output_dir is not None:
                self._save_samples(samples, epoch)
        except Exception as e:
            logger.warning(f"GenerateSamples failed at epoch {epoch + 1}: {e}")

    def generate(self, trainer: "Trainer", num_samples: int):
        """Override this method to generate samples.

        Args:
            trainer: Trainer instance (access trainer.model).
            num_samples: Number of samples to produce.

        Returns:
            Any sample data (will be passed to _save_samples).
        """
        raise NotImplementedError("Override generate() in a subclass")

    def _save_samples(self, samples, epoch: int):
        """Save generated samples to disk. Override for custom formats."""
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.output_dir / f"samples_epoch_{epoch:03d}.pt"
            torch.save(samples, path)
            logger.info(f"Generated samples saved: {path}")


class ConsoleLogger(Callback):
    """Log epoch summaries to console in a standardized format.

    Args:
        log_every_n_epochs: Print summary every N epochs (default 1 = every epoch).
    """

    def __init__(self, log_every_n_epochs: int = 1):
        self.log_every_n_epochs = log_every_n_epochs
        self.train_start_time: Optional[float] = None

    def on_train_begin(self, trainer: "Trainer"):
        self.train_start_time = time.time()

    def on_epoch_end(self, trainer: "Trainer", epoch: int, metrics: Dict[str, float]):
        if (epoch + 1) % self.log_every_n_epochs != 0:
            return

        lr = trainer.optimizer.param_groups[0]["lr"]
        elapsed = time.time() - self.train_start_time if self.train_start_time else 0

        parts = [f"Epoch {epoch + 1}/{trainer.cfg.num_epochs}"]

        # Group metrics by phase
        train_metrics = {k: v for k, v in metrics.items() if k.startswith("train/")}
        val_metrics = {k: v for k, v in metrics.items() if k.startswith("val/")}

        for k, v in train_metrics.items():
            name = k.replace("train/", "")
            parts.append(f"Train {name}: {v:.4f}")

        for k, v in val_metrics.items():
            name = k.replace("val/", "")
            parts.append(f"Val {name}: {v:.4f}")

        parts.append(f"LR: {lr:.6f}")
        parts.append(f"Time: {elapsed:.1f}s")

        logger.info(" | ".join(parts))
