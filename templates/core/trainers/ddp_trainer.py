"""DistributedDataParallel Trainer — multi-GPU training.

Wraps the standard Trainer with DDP support.

Usage:
    # Launch with torchrun
    torchrun --nproc_per_node=4 train.py

    # Or manually
    python -m torch.distributed.launch --nproc_per_node=4 train.py
"""

import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from typing import Dict, Optional, List
import logging

from .trainer import Trainer
from .callbacks import Callback

logger = logging.getLogger(__name__)


def setup_ddp(backend: str = "nccl") -> tuple:
    """Initialize DDP environment.

    Call this at the start of train.py (before creating model/dataloaders).

    Args:
        backend: "nccl" (GPU) or "gloo" (CPU/macOS).

    Returns:
        (local_rank, world_size) tuple.
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        logger.warning("DDP env vars not set. Running single-GPU.")
        return 0, 1

    dist.init_process_group(backend=backend)
    torch.cuda.set_device(local_rank)

    logger.info(f"DDP initialized: rank={rank}, world_size={world_size}, local_rank={local_rank}")
    return local_rank, world_size


def cleanup_ddp():
    """Clean up DDP process group."""
    if dist.is_initialized():
        dist.destroy_process_group()


class DDPTrainer(Trainer):
    """Distributed Data Parallel Trainer.

    Extends the core Trainer with:
    - DDP model wrapping
    - DistributedSampler for data loading
    - Gradient synchronization across GPUs

    Args:
        (Same as Trainer, plus:)
        rank: Local GPU rank.
        world_size: Total number of GPUs.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        cfg,
        rank: int = 0,
        world_size: int = 1,
        tracker=None,
        checkpoint_dir=None,
        scheduler=None,
        callbacks: Optional[List[Callback]] = None,
    ):
        self.rank = rank
        self.world_size = world_size

        # Wrap model with DDP
        device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        if world_size > 1:
            model = DDP(
                model,
                device_ids=[rank] if torch.cuda.is_available() else None,
                find_unused_parameters=False,
            )

        # Replace DataLoader samplers with DistributedSampler
        if world_size > 1:
            train_loader = self._wrap_loader_sampler(train_loader, shuffle=True)
            val_loader = self._wrap_loader_sampler(val_loader, shuffle=False)

        super().__init__(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            cfg=cfg,
            tracker=tracker,
            checkpoint_dir=checkpoint_dir,
            scheduler=scheduler,
            callbacks=callbacks,
        )

    @staticmethod
    def _wrap_loader_sampler(loader: DataLoader, shuffle: bool) -> DataLoader:
        """Replace sampler with DistributedSampler."""
        dataset = loader.dataset
        sampler = DistributedSampler(
            dataset,
            num_replicas=dist.get_world_size() if dist.is_initialized() else 1,
            rank=dist.get_rank() if dist.is_initialized() else 0,
            shuffle=shuffle,
        )
        return DataLoader(
            dataset,
            batch_size=loader.batch_size,
            sampler=sampler,
            num_workers=loader.num_workers,
            pin_memory=loader.pin_memory,
            drop_last=loader.drop_last,
        )

    def train_epoch(self) -> Dict[str, float]:
        """Train one epoch. Sets epoch for DistributedSampler."""
        # Update sampler epoch for proper shuffling
        if self.world_size > 1 and hasattr(self.train_loader.sampler, "set_epoch"):
            self.train_loader.sampler.set_epoch(self.current_epoch)

        return super().train_epoch()

    def is_main_process(self) -> bool:
        """Check if this is the main (rank 0) process."""
        return self.rank == 0 or not dist.is_initialized()
