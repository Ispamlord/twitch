"""Device discovery supports both CUDA and ROCm PyTorch builds."""

import torch


def available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices += [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def resolve_device(requested: str = "auto") -> torch.device:
    """Auto falls back to CPU; an unavailable explicit choice raises."""
    devices = available_devices()
    if requested == "auto":
        return torch.device(devices[1] if len(devices) > 1 else "cpu")
    requested = "cuda:0" if requested == "cuda" else requested
    if requested not in devices:
        raise ValueError(f"Device {requested!r} unavailable; choose from {devices}")
    return torch.device(requested)
