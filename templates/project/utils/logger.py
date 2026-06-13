"""Logging utility — unified console + file logging for training.

Provides setup_logger() that creates a properly configured logger with:
- Console output: clean format, all levels
- File output: verbose format with filenames, all levels
- No duplicate handlers on repeated calls
"""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str = "train",
    log_dir: Optional[Path] = None,
    level: int = logging.INFO,
    log_filename: str = "train.log",
) -> logging.Logger:
    """Create and configure a logger with console + optional file handler.

    Console format:
        [2026-06-12 14:30:00][INFO ][train] Starting training...
    File format:
        [2026-06-12 14:30:00][INFO ][train][trainer.py:42] Starting training...

    Args:
        name: Logger name (use __name__ in modules, "train" for main).
        log_dir: Directory for log file. If None, console output only.
        level: Logging level threshold.
        log_filename: Name of the log file.

    Returns:
        Configured logging.Logger instance.

    Usage:
        # In train.py (main script)
        logger = setup_logger("train", log_dir=run_dir, level=logging.DEBUG)

        # In module files
        logger = logging.getLogger(__name__)
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Prevent duplicate handlers on repeated calls
    if logger.handlers:
        logger.handlers.clear()

    # --- Console Handler ---
    console_fmt = logging.Formatter(
        "[%(asctime)s][%(levelname)-5s][%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(console_fmt)
    console_handler.setLevel(level)
    logger.addHandler(console_handler)

    # --- File Handler (verbose) ---
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        file_fmt = logging.Formatter(
            "[%(asctime)s][%(levelname)-5s][%(name)s]"
            "[%(filename)s:%(lineno)d] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler = logging.FileHandler(
            log_dir / log_filename, encoding="utf-8"
        )
        file_handler.setFormatter(file_fmt)
        file_handler.setLevel(logging.DEBUG)  # Always verbose to file
        logger.addHandler(file_handler)

    return logger


# Convenience: get module-level logger
def get_logger() -> logging.Logger:
    """Get logger for the calling module. Equivalent to logging.getLogger(__name__)."""
    import inspect

    frame = inspect.currentframe().f_back
    module_name = frame.f_globals.get("__name__", "root")
    return logging.getLogger(module_name)
