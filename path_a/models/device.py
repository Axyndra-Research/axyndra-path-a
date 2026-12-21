"""Strict hardware guards, deterministic seeding, and VRAM telemetry for Path A."""
from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_gpu_name(expected_substr: str, device_index: int = 0) -> dict[str, Any]:
    """Fail closed if CUDA is unavailable or device name does not contain `expected_substr`.

    On Chris's Windows host, `nvidia-smi` index 0 is the laptop RTX 4060 and index 1 is RTX 4090.
    Always pass `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=1` before importing torch
    so `cuda:0` maps exclusively to the RTX 4090.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable while expecting GPU matching '{expected_substr}'.")
    name = torch.cuda.get_device_name(device_index)
    if expected_substr.lower() not in name.lower():
        raise RuntimeError(
            f"GPU guard tripped! Expected '{expected_substr}', got cuda:{device_index}='{name}' "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})."
        )
    props = torch.cuda.get_device_properties(device_index)
    return {
        "device_index": device_index,
        "name": name,
        "total_gib": round(props.total_memory / (1024 ** 3), 3),
        "compute_cap": f"{props.major}.{props.minor}",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def reset_peak_vram(device_index: int = 0) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize(device_index)
        torch.cuda.reset_peak_memory_stats(device_index)


def vram_snapshot(device_index: int = 0) -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"alloc_gib": 0.0, "peak_alloc_gib": 0.0, "reserved_gib": 0.0}
    torch.cuda.synchronize(device_index)
    d = 1024 ** 3
    return {
        "alloc_gib": round(torch.cuda.memory_allocated(device_index) / d, 4),
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device_index) / d, 4),
        "reserved_gib": round(torch.cuda.memory_reserved(device_index) / d, 4),
    }
