"""Reproducibility utilities — seed setting and environment logging.

Provides set_seed() to fix all random sources, and get_env_info() to
capture the training environment for experiment tracking.
"""

import random
import numpy as np
import torch
import logging

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42, deterministic: bool = True):
    """Set random seeds for reproducibility across Python, NumPy, PyTorch.

    Args:
        seed: Integer seed value.
        deterministic: If True, enable cudnn.deterministic (slower but
            reproducible GPU results). If False, enable cudnn.benchmark
            for faster training at the cost of non-determinism.

    WARNING:
        deterministic=True may significantly slow down training due to
        cudnn.deterministic mode. For most experiments, seed reproducibility
        at the CPU level (seed only, deterministic=False) is sufficient.

    Example:
        >>> set_seed(42)
        >>> # All subsequent random operations are now deterministic
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # Multi-GPU

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        logger.warning(
            "cudnn.deterministic=True — training may be slower but is reproducible"
        )
    else:
        # Non-deterministic but faster — still seed-controlled at python level
        torch.backends.cudnn.benchmark = True

    logger.info(f"Random seed set to {seed} (deterministic={deterministic})")


def get_env_info() -> dict:
    """Capture environment info for experiment reproducibility.

    Returns:
        Dict with python_version, pytorch_version, cuda_version, gpu info.

    Example:
        >>> info = get_env_info()
        >>> tracker.log_config({"environment": info})
    """
    import sys

    info = {
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "cudnn_version": (
            torch.backends.cudnn.version()
            if torch.cuda.is_available()
            else "N/A"
        ),
    }

    if torch.cuda.is_available():
        info["gpu_count"] = torch.cuda.device_count()
        for i in range(torch.cuda.device_count()):
            info[f"gpu_{i}_name"] = torch.cuda.get_device_name(i)
            info[f"gpu_{i}_memory_gb"] = round(
                torch.cuda.get_device_properties(i).total_mem / 1e9, 1
            )

    return info
