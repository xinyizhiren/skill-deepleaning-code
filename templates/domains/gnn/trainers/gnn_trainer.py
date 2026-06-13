"""GNN Trainer — graph and node classification training loops.

Extends the core Trainer for graph-specific data handling.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class GNNTrainer:
    """Trainer for graph-level classification.

    Args:
        model: GNN model.
        train_loader: Training DataLoader (torch_geometric or standard).
        val_loader: Validation DataLoader.
        criterion: Loss function.
        optimizer: Optimizer.
        cfg: TrainConfig.
        device: torch device.
        tracker: ExperimentTracker.
        checkpoint_dir: Checkpoint directory.
        scheduler: Optional LR scheduler.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        cfg,
        device: torch.device,
        tracker=None,
        checkpoint_dir=None,
        scheduler=None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.cfg = cfg
        self.device = device
        self.tracker = tracker
        self.checkpoint_dir = checkpoint_dir
        self.scheduler = scheduler

        self.current_epoch = 0
        self.best_metric = 0.0

    def train_epoch(self) -> Dict[str, float]:
        """Train one epoch for graph classification."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        use_amp = getattr(self.cfg, "use_amp", False)
        pbar = tqdm(self.train_loader, desc=f"Train E{self.current_epoch + 1:03d}", leave=False)

        for data in pbar:
            data = data.to(self.device)

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = self.model(data.x, data.edge_index, data.batch)
                loss = self.criterion(logits, data.y)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), getattr(self.cfg, "max_grad_norm", 1.0)
            )
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = logits.max(1)
            correct += predicted.eq(data.y).sum().item()
            total += data.y.size(0)

            pbar.set_postfix({
                "loss": f"{total_loss / (pbar.n or 1):.4f}",
                "acc": f"{correct / max(1, total):.4f}",
            })

        return {
            "loss": total_loss / len(self.train_loader),
            "acc": correct / max(1, total),
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate for graph classification."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.val_loader, desc=f"Val   E{self.current_epoch + 1:03d}", leave=False)

        for data in pbar:
            data = data.to(self.device)
            logits = self.model(data.x, data.edge_index, data.batch)
            loss = self.criterion(logits, data.y)

            total_loss += loss.item()
            _, predicted = logits.max(1)
            correct += predicted.eq(data.y).sum().item()
            total += data.y.size(0)

            pbar.set_postfix({
                "loss": f"{total_loss / (pbar.n or 1):.4f}",
                "acc": f"{correct / max(1, total):.4f}",
            })

        return {
            "loss": total_loss / len(self.val_loader),
            "acc": correct / max(1, total),
        }

    def fit(self):
        """Full training loop."""
        logger.info(f"Starting GNN training: {self.cfg.num_epochs} epochs")

        for epoch in range(self.cfg.num_epochs):
            self.current_epoch = epoch

            train_metrics = self.train_epoch()
            if self.tracker:
                self.tracker.log_metrics(train_metrics, step=epoch, phase="train")

            val_metrics = self.validate()
            if self.tracker:
                self.tracker.log_metrics(val_metrics, step=epoch, phase="val")

            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch {epoch + 1}/{self.cfg.num_epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics['acc']:.4f} | "
                f"LR: {lr:.6f}"
            )

            is_best = val_metrics["acc"] > self.best_metric
            if is_best:
                self.best_metric = val_metrics["acc"]

            if self.checkpoint_dir and (is_best or (epoch + 1) % 10 == 0):
                from ...core.utils.checkpoint import save_checkpoint
                save_checkpoint(
                    model=self.model, optimizer=self.optimizer, epoch=epoch,
                    config={}, metrics={**train_metrics, **val_metrics},
                    checkpoint_dir=self.checkpoint_dir, is_best=is_best,
                )

        logger.info(f"Training complete. Best val/acc: {self.best_metric:.4f}")
