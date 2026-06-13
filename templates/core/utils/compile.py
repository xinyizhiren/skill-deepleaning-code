"""torch.compile integration — safe model compilation with fallback.

Provides try_compile() that attempts torch.compile and gracefully falls back.

Usage:
    from utils.compile import try_compile

    model = build_model(cfg.model)
    model = try_compile(model, mode=cfg.training.compile_mode)

    # Log compile status
    print(f"Compiled: {hasattr(model, '_compiled') and model._compiled}")
"""

import torch
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def try_compile(
    model: torch.nn.Module,
    mode: str = "default",
    fullgraph: bool = False,
    dynamic: bool = False,
    backend: str = "inductor",
) -> torch.nn.Module:
    """Attempt to compile the model with torch.compile, with fallback.

    Args:
        model: PyTorch model to compile.
        mode: Compilation mode — "default", "reduce-overhead", or "max-autotune".
        fullgraph: If True, raise error if compilation breaks the graph.
        dynamic: If True, enable dynamic shapes (necessary for NLP variable-length).
        backend: Backend to use — "inductor" (default), "openxla", "eager".

    Returns:
        Compiled model if successful, original model if not.

    Note:
        - torch.compile requires PyTorch >= 2.0
        - On PyTorch < 2.0, returns the original model (no compile)
        - TensorRT and other backends may have additional dependencies

    Example:
        >>> model = try_compile(model, mode="reduce-overhead")
        >>> # Model is now ready for training with Inductor backend
    """
    # Check PyTorch version
    if not hasattr(torch, "compile"):
        logger.warning(
            "torch.compile not available (requires PyTorch >= 2.0). "
            "Skipping compilation."
        )
        model._compiled = False
        return model

    # Validate mode
    valid_modes = {"default", "reduce-overhead", "max-autotune"}
    if mode not in valid_modes:
        logger.warning(
            f"Unknown compile mode: '{mode}'. "
            f"Valid modes: {valid_modes}. Using 'default'."
        )
        mode = "default"

    try:
        logger.info(
            f"Compiling model with torch.compile "
            f"(mode={mode}, backend={backend}, fullgraph={fullgraph}, dynamic={dynamic})"
        )

        compiled_model = torch.compile(
            model,
            mode=mode,
            fullgraph=fullgraph,
            dynamic=dynamic,
            backend=backend,
        )
        compiled_model._compiled = True

        logger.info("Model compiled successfully.")
        return compiled_model

    except Exception as e:
        logger.warning(
            f"torch.compile failed: {e}. "
            f"Falling back to eager mode (no compilation)."
        )
        model._compiled = False
        return model


def get_compile_status(model: torch.nn.Module) -> dict:
    """Report compilation status of a model.

    Returns:
        Dict with compiled (bool), backend (str), mode (str).
    """
    if hasattr(model, "_compiled") and model._compiled:
        return {
            "compiled": True,
            "backend": "inductor",  # torch.compile doesn't expose this easily
            "note": "Model is compiled with torch.compile",
        }
    else:
        return {
            "compiled": False,
            "backend": "eager",
            "note": "Model is running in eager (uncompiled) mode",
        }


def benchmark_forward(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    num_warmup: int = 5,
    num_runs: int = 20,
) -> dict:
    """Benchmark forward pass performance (compiled vs eager).

    Args:
        model: Model to benchmark.
        sample_input: Representative input tensor.
        num_warmup: Number of warm-up iterations.
        num_runs: Number of measurement iterations.

    Returns:
        Dict with mean_time_ms, std_time_ms, throughput (samples/sec).
    """
    import time

    model.eval()
    device = next(model.parameters()).device
    sample_input = sample_input.to(device)

    # Warm up
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(sample_input)

    # Benchmark
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        times = []
        for _ in range(num_runs):
            start.record()
            with torch.no_grad():
                _ = model(sample_input)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
    else:
        times = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(sample_input)
            times.append((time.perf_counter() - t0) * 1000)

    times = torch.tensor(times)
    batch_size = sample_input.shape[0] if hasattr(sample_input, "shape") else 1

    return {
        "mean_time_ms": float(times.mean()),
        "std_time_ms": float(times.std()),
        "throughput_per_sec": float(batch_size / (times.mean() / 1000)),
        "num_runs": num_runs,
        "batch_size": batch_size,
    }
