"""Test Trainer logic.

Tests:
    - One training step converges (loss decreases)
    - Trainer state management (.train()/.eval())
    - Callback integration
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

from conftest import DummyDataset, TinyModel, DummyTrainConfig


class TestTrainerStep:
    """Test that the Trainer can complete one training step."""

    def test_loss_decreases_on_overfit(self, tmp_dir):
        """Train on a tiny dataset and verify loss decreases."""
        from core.trainers.trainer import Trainer

        model = TinyModel(num_classes=2)
        dataset = DummyDataset(num_samples=10, num_classes=2, image_size=32)
        loader = DataLoader(dataset, batch_size=4, shuffle=True)
        val_loader = DataLoader(dataset, batch_size=4, shuffle=False)

        cfg = DummyTrainConfig(num_epochs=5, learning_rate=0.01)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.learning_rate)

        trainer = Trainer(
            model=model,
            train_loader=loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            cfg=cfg,
            checkpoint_dir=tmp_dir,
        )

        # Get initial loss
        initial_loss = trainer.validate()["loss"]

        # Train
        trainer.fit()

        # Final loss
        final_loss = trainer.validate()["loss"]

        # Loss should decrease (overfitting on small data)
        assert final_loss < initial_loss, (
            f"Loss did not decrease: {initial_loss:.4f} -> {final_loss:.4f}"
        )

    def test_model_train_mode_during_training(self, tmp_dir):
        """Model should be in train mode during training."""
        from core.trainers.trainer import Trainer

        model = TinyModel(num_classes=2)
        dataset = DummyDataset(num_samples=10, num_classes=2, image_size=32)
        loader = DataLoader(dataset, batch_size=4, shuffle=True)

        cfg = DummyTrainConfig(num_epochs=1)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        trainer = Trainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            criterion=criterion,
            optimizer=optimizer,
            cfg=cfg,
            checkpoint_dir=tmp_dir,
        )

        # Check training mode during fit
        original_train_fn = trainer.train_epoch

        def train_with_check():
            result = original_train_fn()
            assert model.training, "Model should be in training mode"
            return result

        trainer.train_epoch = train_with_check
        trainer.fit()

    def test_early_stopping_triggers(self, tmp_dir):
        """Early stopping should stop training when loss plateaus."""
        from core.trainers.trainer import Trainer
        from core.trainers.callbacks import EarlyStopping

        model = TinyModel(num_classes=2)
        dataset = DummyDataset(num_samples=10, num_classes=2, image_size=32)
        loader = DataLoader(dataset, batch_size=4, shuffle=True)

        cfg = DummyTrainConfig(num_epochs=100)  # Many epochs
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

        trainer = Trainer(
            model=model,
            train_loader=loader,
            val_loader=loader,
            criterion=criterion,
            optimizer=optimizer,
            cfg=cfg,
            checkpoint_dir=tmp_dir,
            callbacks=[
                EarlyStopping(monitor="val/loss", patience=2, mode="min"),
            ],
        )

        trainer.fit()
        # Should stop early (not run all 100 epochs)
        assert trainer.current_epoch < cfg.num_epochs - 1
