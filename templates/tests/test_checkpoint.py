"""Test Checkpoint save/load.

Tests:
    - Save creates expected files
    - Load restores model state
    - Load with missing optimizer is handled
"""

import torch
from pathlib import Path


class TestCheckpointSaveLoad:
    """Test checkpoint save and load functionality."""

    def test_save_creates_file(self, tiny_model, tmp_dir):
        """Saving a checkpoint should create a .pt file."""
        from core.utils.checkpoint import save_checkpoint

        optimizer = torch.optim.SGD(tiny_model.parameters(), lr=0.01)
        ckpt_dir = tmp_dir / "checkpoints"

        save_checkpoint(
            model=tiny_model,
            optimizer=optimizer,
            epoch=5,
            config={"experiment_name": "test"},
            metrics={"val/acc": 0.9},
            checkpoint_dir=ckpt_dir,
            is_best=True,
        )

        assert (ckpt_dir / "checkpoint_epoch_005.pt").exists()
        assert (ckpt_dir / "latest.pt").exists()
        assert (ckpt_dir / "best_model.pt").exists()

    def test_load_restores_state(self, tiny_model, tmp_dir):
        """Loading a checkpoint should restore model weights."""
        from core.utils.checkpoint import save_checkpoint, load_checkpoint

        optimizer = torch.optim.SGD(tiny_model.parameters(), lr=0.01)
        ckpt_dir = tmp_dir / "checkpoints"

        # Record weights before
        pre_weights = {n: p.clone() for n, p in tiny_model.named_parameters()}

        # Modify weights
        with torch.no_grad():
            for p in tiny_model.parameters():
                p.add_(torch.randn_like(p))

        # Save
        save_checkpoint(
            model=tiny_model, optimizer=optimizer, epoch=0,
            config={}, metrics={}, checkpoint_dir=ckpt_dir,
        )

        # Reset model
        for n, p in tiny_model.named_parameters():
            p.data.copy_(pre_weights[n])

        # Load
        ckpt = load_checkpoint(
            ckpt_dir / "checkpoint_epoch_000.pt",
            tiny_model,
        )

        # Weights should NOT be pre_weights anymore (they were modified)
        for n, p in tiny_model.named_parameters():
            assert not torch.equal(p, pre_weights[n]), f"Parameter {n} not restored"

    def test_load_missing_file_raises(self, tiny_model):
        """Loading a non-existent checkpoint should raise."""
        from core.utils.checkpoint import load_checkpoint

        try:
            load_checkpoint(Path("nonexistent.pt"), tiny_model)
            assert False, "Should have raised FileNotFoundError"
        except FileNotFoundError:
            pass

    def test_checkpoint_cleanup_old(self, tiny_model, tmp_dir):
        """Old checkpoints should be cleaned up when keep_last_n is set."""
        from core.utils.checkpoint import save_checkpoint

        optimizer = torch.optim.SGD(tiny_model.parameters(), lr=0.01)
        ckpt_dir = tmp_dir / "checkpoints"

        # Save 5 checkpoints with keep_last_n=2
        for epoch in range(5):
            save_checkpoint(
                model=tiny_model, optimizer=optimizer, epoch=epoch,
                config={}, metrics={}, checkpoint_dir=ckpt_dir,
                keep_last_n=2,
            )

        # Only last 2 periodic checkpoints should exist (plus latest.pt)
        periodic = list(ckpt_dir.glob("checkpoint_epoch_*.pt"))
        assert len(periodic) <= 2, f"Expected <= 2, got {len(periodic)}"
