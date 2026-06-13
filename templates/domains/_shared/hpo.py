"""Hyperparameter Optimization — Optuna integration as a Callback.

Provides OptunaCallback that integrates Optuna hyperparameter search
into the standard training loop.

Usage:
    import optuna
    from hpo import OptunaCallback

    def objective(trial):
        cfg.training.learning_rate = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
        cfg.training.batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

        trainer = Trainer(..., callbacks=[OptunaCallback(trial)])
        trainer.fit()
        return trainer.best_metric

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)
"""

import logging
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)


class OptunaCallback:
    """Optuna hyperparameter optimization callback.

    Integrates with Optuna trials for automated HP search.
    Reports intermediate values and handles pruning.

    Args:
        trial: Optuna Trial object.
        monitor: Metric to optimize.
        report_every_n_epochs: How often to report to Optuna.

    Example:
        >>> import optuna
        >>> trial = ...  # from optuna objective function
        >>> trainer = Trainer(
        ...     model, train_loader, val_loader, criterion, optimizer, cfg,
        ...     callbacks=[OptunaCallback(trial, monitor="val/acc")],
        ... )
    """

    def __init__(
        self,
        trial,
        monitor: str = "val/loss",
        report_every_n_epochs: int = 1,
    ):
        try:
            import optuna
        except ImportError:
            raise ImportError(
                "optuna is required for HPO. Install with: pip install optuna"
            )

        self.trial = trial
        self.monitor = monitor
        self.report_every_n_epochs = report_every_n_epochs
        self.best_value: Optional[float] = None

    def on_epoch_end(self, trainer, epoch: int, metrics: dict):
        """Report metrics to Optuna and handle pruning."""
        if self.monitor not in metrics:
            return

        if (epoch + 1) % self.report_every_n_epochs != 0:
            return

        value = metrics[self.monitor]

        # Report intermediate value
        self.trial.report(value, step=epoch)

        # Track best
        if self.best_value is None:
            self.best_value = value
        elif "loss" in self.monitor:
            self.best_value = min(self.best_value, value)
        else:
            self.best_value = max(self.best_value, value)

        # Pruning
        if self.trial.should_prune():
            logger.info(
                f"Trial pruned at epoch {epoch + 1} "
                f"(best {self.monitor}={self.best_value:.4f})"
            )
            trainer._prune_flag = True
            raise optuna.TrialPruned()


def suggest_hyperparameters(trial, cfg) -> dict:
    """Convenience function: suggest common DL hyperparameters.

    Args:
        trial: Optuna Trial.
        cfg: Current ExperimentConfig (provides default ranges).

    Returns:
        Dict of suggested parameter overrides.
    """
    import optuna

    suggestions = {}

    # Learning rate
    suggestions["learning_rate"] = trial.suggest_float(
        "lr",
        cfg.training.learning_rate * 0.1,
        cfg.training.learning_rate * 10,
        log=True,
    )

    # Batch size (power of 2 or categorical)
    suggestions["batch_size"] = trial.suggest_categorical(
        "batch_size",
        [16, 32, 64, 128, 256],
    )

    # Weight decay
    suggestions["weight_decay"] = trial.suggest_float(
        "weight_decay",
        1e-6, 1e-2,
        log=True,
    )

    # Optimizer
    suggestions["optimizer"] = trial.suggest_categorical(
        "optimizer",
        ["adam", "adamw", "sgd"],
    )

    # Dropout
    suggestions["dropout"] = trial.suggest_float(
        "dropout",
        0.0, 0.5,
    )

    # AMP
    suggestions["use_amp"] = trial.suggest_categorical(
        "use_amp",
        [True, False],
    )

    return suggestions
