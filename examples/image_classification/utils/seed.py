"""Reproducibility utilities for the example project."""
import random
import numpy as np
import torch
import logging

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True
    logger.info(f"Random seed set to {seed} (deterministic={deterministic})")


def get_env_info() -> dict:
    import sys
    info = {
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else "N/A",
    }
    if torch.cuda.is_available():
        info["gpu_count"] = torch.cuda.device_count()
        for i in range(torch.cuda.device_count()):
            info[f"gpu_{i}_name"] = torch.cuda.get_device_name(i)
            info[f"gpu_{i}_memory_gb"] = round(
                torch.cuda.get_device_properties(i).total_mem / 1e9, 1
            )
    return info
