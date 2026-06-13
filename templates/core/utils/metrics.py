"""Experiment tracking — unified interface for TensorBoard, W&B, and JSON.

Provides ExperimentTracker that abstracts away the logging backend so training
code doesn't need to know whether we're using TensorBoard, W&B, or plain JSON.

Metric naming convention: {phase}/{metric_name}
  Examples: "train/loss", "val/accuracy", "train/learning_rate"
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ExperimentTracker:
    """Unified experiment tracking.

    Logs metrics to TensorBoard (if enabled), W&B (if project specified),
    and always saves a local JSON history.

    Args:
        experiment_name: Human-readable experiment identifier.
        output_dir: Root directory for all runs.
        use_tensorboard: Enable TensorBoard logging.
        wandb_project: W&B project name (None to disable).
        wandb_entity: W&B entity/team name.
        config: Optional config dict to log as hyperparameters.

    Usage:
        tracker = ExperimentTracker(
            experiment_name="baseline_v1",
            output_dir="./runs",
            use_tensorboard=True,
        )
        tracker.log_metrics({"loss": 0.5, "acc": 0.8}, step=0, phase="train")
        tracker.log_metrics({"loss": 0.6, "acc": 0.75}, step=0, phase="val")
        tracker.save_metrics()
        tracker.close()
    """

    def __init__(
        self,
        experiment_name: str,
        output_dir: str = "./runs",
        use_tensorboard: bool = True,
        wandb_project: Optional[str] = None,
        wandb_entity: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_name = f"{self.timestamp}_{experiment_name}"
        self.run_dir = Path(output_dir) / self.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Metrics history (always saved as JSON)
        self.metrics_history: Dict[str, list] = {}

        # TensorBoard
        self.writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(
                    log_dir=str(self.run_dir / "tensorboard")
                )
                logger.info(f"TensorBoard logging to {self.run_dir / 'tensorboard'}")
            except ImportError:
                logger.warning(
                    "TensorBoard not available. Install with: pip install tensorboard"
                )

        # W&B
        self.wandb_run = None
        if wandb_project is not None:
            try:
                import wandb

                self.wandb_run = wandb.init(
                    project=wandb_project,
                    entity=wandb_entity,
                    name=self.run_name,
                    dir=str(self.run_dir),
                    config=config,
                    reinit=True,
                )
                logger.info(f"W&B logging to project: {wandb_project}")
            except ImportError:
                logger.warning(
                    "W&B not available. Install with: pip install wandb"
                )

        # Log config as hparams
        if config is not None:
            self.log_config(config)

        logger.info(f"Experiment run directory: {self.run_dir}")

    @property
    def checkpoint_dir(self) -> Path:
        """Standard checkpoint directory for this run."""
        ckpt_dir = self.run_dir / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        return ckpt_dir

    def log_metrics(
        self, metrics: Dict[str, float], step: int, phase: str = "train"
    ):
        """Log a dictionary of metrics.

        Args:
            metrics: Dict of metric_name -> scalar value.
            step: Global step (usually epoch number).
            phase: "train" or "val" — prepended to metric name.
        """
        for name, value in metrics.items():
            key = f"{phase}/{name}"
            self.metrics_history.setdefault(key, []).append(value)

            if self.writer is not None:
                self.writer.add_scalar(key, value, step)
            if self.wandb_run is not None:
                self.wandb_run.log({key: value, "epoch": step})

    def log_config(self, config: Dict[str, Any]):
        """Record hyperparameters."""
        if self.writer is not None:
            config_str = json.dumps(config, indent=2, ensure_ascii=False)
            self.writer.add_text("config", f"```json\n{config_str}\n```")
        if self.wandb_run is not None:
            self.wandb_run.config.update(config)

    def save_metrics(self):
        """Save full metrics history to JSON file."""
        output_path = self.run_dir / "metrics.json"
        with open(output_path, "w") as f:
            json.dump(self.metrics_history, f, indent=2, ensure_ascii=False)
        logger.info(f"Metrics history saved to {output_path}")

    def close(self):
        """Clean up all writers."""
        self.save_metrics()
        if self.writer is not None:
            self.writer.close()
        if self.wandb_run is not None:
            self.wandb_run.finish()
        logger.info("Experiment tracker closed.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
