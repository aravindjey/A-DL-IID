"""Deterministic seeding, environment capture, and hardware profiling utilities."""

from __future__ import annotations

import os
import platform
import random
from typing import Any

import numpy as np
import psutil
import torch


def set_global_seed(seed: int = 42) -> None:
    """Fix all RNG seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(False)


def configure_quantization_engine() -> str:
    """Select an available PyTorch quantized backend (qnnpack on ARM64, fbgemm on x86)."""
    supported = torch.backends.quantized.supported_engines
    if "qnnpack" in supported:
        torch.backends.quantized.engine = "qnnpack"
        return "qnnpack"
    if "fbgemm" in supported:
        torch.backends.quantized.engine = "fbgemm"
        return "fbgemm"
    return "none"


def get_device(prefer_gpu: bool = False) -> torch.device:
    """Return torch.device; defaults to CPU for deterministic INT8 parity unless GPU requested."""
    if prefer_gpu:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


def get_environment_metadata() -> dict[str, Any]:
    """Capture hardware and software environment metadata for experiment logs."""
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "quant_engine": configure_quantization_engine(),
    }
