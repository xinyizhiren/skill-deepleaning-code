#!/usr/bin/env python3
"""SST-2 Sentiment Classification — NLP 完整示例项目

使用 BERT 微调 Stanford Sentiment Treebank (SST-2) 二分类任务。
该项目完全遵循 dl-code-standards 规范，展示 NLP 领域模板的用法。

Usage:
    python train.py                           # 使用默认配置
    python train.py --epochs 5 --lr 2e-5       # 覆盖超参
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import ExperimentConfig
from utils.logger import setup_logger
from utils.metrics import ExperimentTracker
from utils.seed import set_seed, get_env_info
from data.dataset import TextClassificationDataset
from data.tokenizer_utils import load_tokenizer
from models.transformer import TransformerClassifier
from trainers.nlp_trainer import NLPTrainer

import logging


def main():
    # ---- 1. Config ----
    cfg = ExperimentConfig.from_yaml("config.yaml")
    if cfg.device == "auto":
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- 2. Reproducibility ----
    set_seed(cfg.seed, deterministic=False)

    # ---- 3. Logger & Tracker ----
    tracker = ExperimentTracker(
        experiment_name=cfg.experiment_name,
        output_dir=cfg.output_dir,
        use_tensorboard=True,
        config=cfg.to_dict(),
    )
    logger = setup_logger("train", log_dir=tracker.run_dir, level=logging.INFO)
    env_info = get_env_info()
    tracker.log_config({"environment": env_info})

    logger.info("=" * 60)
    logger.info(f"Experiment: {cfg.experiment_name}")
    logger.info(f"Run dir:    {tracker.run_dir}")
    logger.info(f"Device:     {cfg.device}")
    logger.info(f"PyTorch:    {env_info['pytorch_version']}")
    logger.info("=" * 60)
    cfg.save(str(tracker.run_dir / "config.yaml"))

    # ---- 4. Device ----
    device = torch.device(cfg.device)

    # ---- 5. Tokenizer ----
    logger.info("Loading tokenizer...")
    tokenizer = load_tokenizer(cfg.model.pretrained_name)
    logger.info(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    # ---- 6. Data ----
    logger.info("Loading SST-2 dataset...")
    from datasets import load_dataset

    raw_dataset = load_dataset("sst2")
    train_texts = raw_dataset["train"]["sentence"]
    train_labels = raw_dataset["train"]["label"]
    val_texts = raw_dataset["validation"]["sentence"]
    val_labels = raw_dataset["validation"]["label"]

    train_dataset = TextClassificationDataset(
        texts=train_texts,
        labels=train_labels,
        tokenizer=tokenizer,
        max_length=cfg.data.max_seq_length,
    )
    val_dataset = TextClassificationDataset(
        texts=val_texts,
        labels=val_labels,
        tokenizer=tokenizer,
        max_length=cfg.data.max_seq_length,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.training.batch_size * 2,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
    )

    logger.info(
        f"Train: {len(train_dataset)} samples, "
        f"Val: {len(val_dataset)} samples"
    )

    # ---- 7. Model ----
    logger.info(f"Loading model: {cfg.model.pretrained_name}")
    model = TransformerClassifier(
        pretrained_name=cfg.model.pretrained_name,
        num_labels=cfg.model.num_classes,
        dropout=cfg.model.dropout,
    )
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"Parameters: {n_params:,} total, {trainable:,} trainable"
    )

    # ---- 8. Optimizer & Scheduler ----
    # Use standard optimizer (model computes loss internally)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )

    from transformers import get_linear_schedule_with_warmup

    total_steps = (
        len(train_loader)
        * cfg.training.num_epochs
        // cfg.training.gradient_accumulation_steps
    )
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ---- 9. Trainer ----
    trainer = NLPTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=None,  # Loss computed inside model
        optimizer=optimizer,
        cfg=cfg.training,
        tracker=tracker,
        checkpoint_dir=tracker.checkpoint_dir,
        scheduler=scheduler,
    )

    # ---- 10. Train ----
    try:
        trainer.fit()
    except KeyboardInterrupt:
        logger.info("Interrupted! Saving checkpoint...")
        from utils.checkpoint import save_checkpoint

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=trainer.current_epoch,
            config=cfg.to_dict(),
            metrics={"interrupted": 1.0},
            checkpoint_dir=tracker.checkpoint_dir,
            scheduler=scheduler,
            scaler=trainer.scaler,
        )
    finally:
        tracker.close()

    logger.info("Done!")


if __name__ == "__main__":
    main()
