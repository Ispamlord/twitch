import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from video_highlight.core.device import resolve_device
from video_highlight.datasets.custom import CustomDataset, validate_prepared
from video_highlight.storage.json_store import save_json
from video_highlight.training.checkpoint import load_model

from .metrics import classification_metrics, ranking_metrics


def benchmark(
    checkpoints: list[Path],
    dataset: Path,
    output: Path,
    device_name: str = "auto",
    threshold: float = 0.5,
) -> list[dict]:
    """Evaluate checkpoints against the same persisted held-out split."""
    prepared = json.loads(dataset.read_text("utf-8"))
    validate_prepared(prepared, verify_sources=True)
    device = resolve_device(device_name)
    rows = []
    for checkpoint in checkpoints:
        model, config, payload = load_model(checkpoint)
        provenance = payload["provenance"]
        if provenance.get("dataset_hash") != prepared["dataset_hash"]:
            raise ValueError("Checkpoint was not trained with this dataset and split")
        data = CustomDataset(prepared, "test", config)
        model.to(device).eval()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        targets, scores = [], []
        with torch.inference_mode():
            for frames, labels in DataLoader(data, batch_size=config.runtime.batch_size):
                scores.extend(model(frames.to(device)).sigmoid().cpu().tolist())
                targets.extend(labels.tolist())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        per_video = []
        for video_id in sorted({e["video_id"] for e in data.examples}):
            indices = [i for i, e in enumerate(data.examples) if e["video_id"] == video_id]
            metrics = classification_metrics(
                [targets[i] for i in indices], [scores[i] for i in indices], threshold
            )
            if metrics["average_precision"] is not None:
                per_video.append(metrics["average_precision"])
        row = {
            "checkpoint": str(checkpoint),
            "architecture": config.model.name,
            "dataset_hash": prepared["dataset_hash"],
            "split_id": prepared["split_id"],
            "seed": config.runtime.seed,
            "device": str(device),
            "analysis_seconds": time.perf_counter() - start,
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "weights_bytes": checkpoint.stat().st_size,
            "vram_bytes": torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
            "map_per_video": float(np.mean(per_video)) if per_video else None,
            **classification_metrics(targets, scores, threshold),
            **ranking_metrics(targets, scores, threshold=threshold),
        }
        rows.append(row)
    if not rows:
        raise ValueError("No checkpoints supplied")
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "comparison.json", rows)
    pd.DataFrame(rows).to_csv(output / "comparison.csv", index=False)
    return rows
