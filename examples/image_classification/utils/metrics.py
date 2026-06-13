"""Experiment tracking for the example project."""
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class ExperimentTracker:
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
        self.metrics_history: Dict[str, list] = {}

        self.writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=str(self.run_dir / "tensorboard"))
            except ImportError:
                logger.warning("TensorBoard not available.")

        self.wandb_run = None
        if wandb_project is not None:
            try:
                import wandb
                self.wandb_run = wandb.init(
                    project=wandb_project, entity=wandb_entity,
                    name=self.run_name, dir=str(self.run_dir),
                    config=config, reinit=True,
                )
            except ImportError:
                logger.warning("W&B not available.")

        if config:
            self.log_config(config)
        logger.info(f"Run directory: {self.run_dir}")

    @property
    def checkpoint_dir(self) -> Path:
        (self.run_dir / "checkpoints").mkdir(exist_ok=True)
        return self.run_dir / "checkpoints"

    def log_metrics(self, metrics: Dict[str, float], step: int, phase: str = "train"):
        for name, value in metrics.items():
            key = f"{phase}/{name}"
            self.metrics_history.setdefault(key, []).append(value)
            if self.writer:
                self.writer.add_scalar(key, value, step)
            if self.wandb_run:
                self.wandb_run.log({key: value, "epoch": step})

    def log_config(self, config: Dict[str, Any]):
        if self.writer:
            self.writer.add_text("config", json.dumps(config, indent=2))
        if self.wandb_run:
            self.wandb_run.config.update(config)

    def save_metrics(self):
        with open(self.run_dir / "metrics.json", "w") as f:
            json.dump(self.metrics_history, f, indent=2)

    def close(self):
        self.save_metrics()
        if self.writer:
            self.writer.close()
        if self.wandb_run:
            self.wandb_run.finish()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
