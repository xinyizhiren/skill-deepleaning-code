"""NLP Trainer — handles dict batches from tokenizer.

Extends the core Trainer to work with HuggingFace-style dictionary batches
(instead of (inputs, targets) tuples). The core Trainer already handles
dict batches via isinstance checks, so this is a thin adapter.

Usage:
    trainer = NLPTrainer(
        model=transformer_model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=None,  # loss is computed inside the model
        optimizer=optimizer,
        cfg=cfg,
        callbacks=[...],
    )
    trainer.fit()
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Optional
import logging

from ...core.trainers.trainer import Trainer
from ...core.trainers.callbacks import Callback

logger = logging.getLogger(__name__)


class NLPTrainer(Trainer):
    """Trainer for HuggingFace-style models with dict batches.

    Differences from base Trainer:
        - train_epoch works with dict batches (input_ids, attention_mask, labels)
        - Loss is computed inside model.forward() (HF convention)
        - Accuracy metric uses logits.argmax vs labels
    """

    def train_epoch(self) -> Dict[str, float]:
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
            # Move batch to device
            batch = {
                k: v.to(self.device, non_blocking=True)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor)
            }
            labels = batch.pop("labels", None)

            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = self.model(**batch)
                logits = outputs["logits"]

                if "loss" in outputs:
                    loss = outputs["loss"]
                elif labels is not None:
                    loss = self.criterion(logits, labels)
                else:
                    raise ValueError("No loss in model outputs and no labels in batch")

                loss = loss / grad_accum

            self.scaler.scale(loss).backward()

            if (batch_idx + 1) % grad_accum == 0:
                self.scaler.unscale_(self.optimizer)
                max_norm = getattr(self.cfg, "max_grad_norm", 1.0)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            item_loss = loss.item() * grad_accum
            total_loss += item_loss

            if labels is not None:
                _, predicted = logits.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)

            pbar.set_postfix({
                "loss": f"{total_loss / (batch_idx + 1):.4f}",
                "acc": f"{correct / max(1, total):.4f}",
            })

        return {
            "loss": total_loss / len(self.train_loader),
            "acc": correct / max(1, total),
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(
            self.val_loader,
            desc=f"Val   E{self.current_epoch + 1:03d}",
            leave=False,
        )

        for batch in pbar:
            batch = {
                k: v.to(self.device, non_blocking=True)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor)
            }
            labels = batch.pop("labels", None)

            outputs = self.model(**batch)
            logits = outputs["logits"]

            if "loss" in outputs:
                total_loss += outputs["loss"].item()
            elif labels is not None:
                total_loss += self.criterion(logits, labels).item()

            if labels is not None:
                _, predicted = logits.max(1)
                correct += predicted.eq(labels).sum().item()
                total += labels.size(0)

            pbar.set_postfix({
                "loss": f"{total_loss / (pbar.n / (total or 1)):.4f}",
                "acc": f"{correct / max(1, total):.4f}",
            })

        return {
            "loss": total_loss / len(self.val_loader),
            "acc": correct / max(1, total),
        }
