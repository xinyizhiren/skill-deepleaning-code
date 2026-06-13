"""Standard evaluation/inference loop.

Provides an Evaluator class for batch inference and metric computation,
decoupled from the Trainer. Can be used standalone for inference-only
scenarios or plugged into training for validation.

Usage:
    evaluator = Evaluator(model, device)
    predictions = evaluator.predict(dataloader)  # raw outputs
    metrics = evaluator.evaluate(dataloader, [Accuracy(), F1Score()])
    evaluator.save_predictions(predictions, "preds.npy")
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
from typing import Dict, List, Optional, Callable, Any
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Evaluator:
    """Run inference and compute metrics on a trained model.

    Args:
        model: Trained PyTorch model.
        device: Device for inference.
        transform_fn: Optional function to transform model outputs before
            metric computation (e.g., argmax for classification).
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device = None,
        transform_fn: Optional[Callable] = None,
    ):
        self.model = model
        self.device = device or next(model.parameters()).device
        self.model.to(self.device)
        self.model.eval()
        self.transform_fn = transform_fn

    @torch.no_grad()
    def predict(
        self,
        dataloader: DataLoader,
        return_targets: bool = False,
    ) -> Any:
        """Run inference on a dataloader.

        Args:
            dataloader: DataLoader yielding (inputs, [targets]).
            return_targets: If True, return (outputs, targets) tuple.

        Returns:
            np.ndarray of predictions, or (predictions, targets) if return_targets=True.
        """
        all_outputs = []
        all_targets = [] if return_targets else None

        pbar = tqdm(dataloader, desc="Inference", leave=False)

        for batch in pbar:
            if isinstance(batch, (tuple, list)):
                inputs = batch[0]
                targets = batch[1] if len(batch) > 1 and return_targets else None
            elif isinstance(batch, dict):
                inputs = batch.get("input_ids") or batch.get("pixel_values") or list(batch.values())[0]
                targets = batch.get("labels") if return_targets else None
            else:
                inputs = batch

            inputs = inputs.to(self.device)
            outputs = self.model(inputs)

            if self.transform_fn:
                outputs = self.transform_fn(outputs)

            all_outputs.append(outputs.cpu().numpy())

            if targets is not None:
                all_targets.append(targets.cpu().numpy())

        predictions = np.concatenate(all_outputs, axis=0)

        if return_targets:
            targets_array = np.concatenate(all_targets, axis=0)
            return predictions, targets_array

        return predictions

    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        metrics: List[Callable[[np.ndarray, np.ndarray], float]],
    ) -> Dict[str, float]:
        """Run evaluation with ground-truth labels.

        Args:
            dataloader: DataLoader yielding (inputs, targets) tuples.
            metrics: List of metric functions f(predictions, targets) -> float.

        Returns:
            Dict of metric_name -> value.
        """
        predictions, targets = self.predict(dataloader, return_targets=True)
        results = {}

        for metric_fn in metrics:
            name = getattr(metric_fn, "__name__", metric_fn.__class__.__name__)
            try:
                results[name] = metric_fn(predictions, targets)
            except Exception as e:
                logger.warning(f"Metric {name} failed: {e}")
                results[name] = float("nan")

        return results

    def save_predictions(
        self,
        predictions: np.ndarray,
        output_path: Path,
        metadata: Optional[Dict] = None,
    ):
        """Save predictions to disk.

        Args:
            predictions: Numpy array of predictions.
            output_path: Output file path (.npy or .npz).
            metadata: Optional dict to save alongside predictions.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.suffix == ".npz":
            save_dict = {"predictions": predictions}
            if metadata:
                # Convert metadata to saveable format
                save_dict["metadata"] = np.array(
                    list(str(metadata).encode())
                )
            np.savez(output_path, **save_dict)
        else:
            np.save(output_path, predictions)

        logger.info(f"Predictions saved to {output_path}")


# ---- Common Metric Functions ----

def accuracy(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Classification accuracy.

    Args:
        predictions: (N, C) logits or (N,) class indices.
        targets: (N,) integer class labels.

    Returns:
        Accuracy as float in [0, 1].
    """
    if predictions.ndim > 1:
        predictions = predictions.argmax(axis=1)
    return float((predictions == targets).mean())


def top_k_accuracy(predictions: np.ndarray, targets: np.ndarray, k: int = 5) -> float:
    """Top-K classification accuracy.

    Args:
        predictions: (N, C) logits.
        targets: (N,) integer class labels.
        k: Number of top predictions to consider.

    Returns:
        Top-K accuracy as float in [0, 1].
    """
    if predictions.ndim == 1:
        return accuracy(predictions, targets)

    top_k_preds = np.argsort(predictions, axis=1)[:, -k:]
    return float(np.any(top_k_preds == targets.reshape(-1, 1), axis=1).mean())


def f1_score_binary(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Binary F1 score.

    Args:
        predictions: (N,) probabilities or logits.
        targets: (N,) binary labels.

    Returns:
        F1 score as float.
    """
    if predictions.ndim > 1:
        predictions = predictions[:, 1]  # Positive class probability
    pred_labels = (predictions > 0.5).astype(int)
    tp = ((pred_labels == 1) & (targets == 1)).sum()
    fp = ((pred_labels == 1) & (targets == 0)).sum()
    fn = ((pred_labels == 0) & (targets == 1)).sum()

    if tp + fp + fn == 0:
        return 0.0
    return float(tp / (tp + 0.5 * (fp + fn)))


def mse(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Mean Squared Error for regression."""
    return float(((predictions - targets) ** 2).mean())


def mae(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Mean Absolute Error for regression."""
    return float(np.abs(predictions - targets).mean())
