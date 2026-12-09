"""Atomic checkpoints load with weights_only=True, including optimizer state."""

import os
import tempfile
from pathlib import Path

import torch

from video_highlight.core.config import AppConfig
from video_highlight.models.registry import default_registry


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".pt")
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_checkpoint(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported checkpoint schema")
    return payload


def load_model(path: Path):
    """Restore full parameters offline, without re-downloading ImageNet weights."""
    payload = load_checkpoint(path)
    config = AppConfig.model_validate(payload["config"])
    model = default_registry().create(config.model.name, config.model, load_pretrained=False)
    model.load_state_dict(payload["model"])
    return model, config, payload
