#!/usr/bin/env python3
"""Inference/Evaluation entry point — run a trained model on new data.

Usage:
    python inference.py --checkpoint runs/xxx/checkpoints/best_model.pt --data_dir ./test_data
    python inference.py --checkpoint runs/xxx/checkpoints/best_model.pt --config config.yaml
"""

import argparse
import sys
from pathlib import Path

import torch
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import ExperimentConfig
from evaluators.evaluator import Evaluator, accuracy, top_k_accuracy
from utils.logger import setup_logger

logger = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference with a trained model.",
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint (.pt).",
    )
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to experiment config.",
    )
    parser.add_argument(
        "--data_dir", type=str, default=None,
        help="Path to data directory (overrides config).",
    )
    parser.add_argument(
        "--output", type=str, default="predictions.npy",
        help="Output path for predictions.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=None,
        help="Override batch size.",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Force device.",
    )
    return parser.parse_args()


def main():
    global logger

    args = parse_args()

    # ---- 1. Load Config ----
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.data_dir:
        cfg.data.data_dir = args.data_dir
    if args.batch_size:
        cfg.training.batch_size = args.batch_size
    if args.device:
        cfg.device = args.device

    # ---- 2. Setup Logging ----
    log_dir = Path(args.checkpoint).parent.parent / "inference_logs"
    logger = setup_logger("inference", log_dir=log_dir)

    # ---- 3. Device ----
    device = torch.device(cfg.device if cfg.device != "auto"
                          else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"Device: {device}")

    # ---- 4. Load Model ----
    logger.info(f"Loading model from {args.checkpoint}")

    # Import model builder (domain-specific)
    from models.model import build_model
    model = build_model(cfg.model)

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    logger.info(
        f"Model loaded (epoch={checkpoint.get('epoch', '?')}, "
        f"metrics={checkpoint.get('metrics', {})})"
    )

    # ---- 5. Data ----
    logger.info("Loading data...")
    from data.dataset import ImageDataset, build_transforms
    # TODO: Adapt to your specific data loading
    # _, test_transform = build_transforms(
    #     image_size=cfg.data.image_size,
    #     augment=False,
    # )
    # test_dataset = ImageDataset(test_paths, test_labels, transform=test_transform)
    # test_loader = DataLoader(
    #     test_dataset,
    #     batch_size=cfg.training.batch_size * 2,
    #     shuffle=False,
    #     num_workers=cfg.data.num_workers,
    #     pin_memory=True,
    # )

    # ---- 6. Run Inference ----
    # evaluator = Evaluator(model, device)
    #
    # if test_loader has labels:
    #     metrics = evaluator.evaluate(test_loader, [accuracy, top_k_accuracy])
    #     logger.info(f"Evaluation results: {metrics}")
    #
    # predictions = evaluator.predict(test_loader)
    # evaluator.save_predictions(predictions, args.output)
    #
    # logger.info(f"Predictions saved to {args.output}")

    logger.info("Inference complete.")


if __name__ == "__main__":
    main()
