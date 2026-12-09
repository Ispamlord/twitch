"""Content-addressed feature cache, including actual encoder weights."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from video_highlight.storage.json_store import save_json


def weights_hash(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class FeatureCache:
    """Store numerical arrays without executable pickle payloads."""

    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(
        *,
        video_id: str,
        start: float,
        end: float,
        architecture: str,
        weights: str,
        preprocessing: dict,
        shape: list[int],
    ) -> str:
        payload = dict(
            video=video_id,
            start=start,
            end=end,
            architecture=architecture,
            weights=weights,
            preprocessing=preprocessing,
            shape=shape,
            format="float32-v1",
        )
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def get(self, key: str) -> torch.Tensor | None:
        path = self.directory / f"{key}.npy"
        if not path.exists():
            return None
        array = np.load(path, allow_pickle=False)
        if array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f"Invalid cached features: {path}")
        return torch.from_numpy(array)

    def record_source(self, key: str, video_id: str) -> None:
        """An audit index for disk accounting; not used to validate cached tensors."""
        path = self.directory / f"{key}.source.json"
        if not path.exists():
            save_json(path, {"schema_version": 1, "video_id": video_id})

    def put(self, key: str, features: torch.Tensor) -> None:
        fd, temporary = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as stream:
                np.save(stream, features.detach().cpu().float().numpy(), allow_pickle=False)
            os.replace(temporary, self.directory / f"{key}.npy")
        finally:
            Path(temporary).unlink(missing_ok=True)
