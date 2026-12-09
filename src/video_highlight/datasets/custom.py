"""Manifest preparation and lazy frame loading for training."""

import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from video_highlight.core.config import AppConfig
from video_highlight.core.entities import VideoMetadata, VideoSegment
from video_highlight.storage.json_store import save_json
from video_highlight.video.frame_sampler import FrameSampler
from video_highlight.video.metadata import content_hash
from video_highlight.video.reader import VideoReader
from video_highlight.video.segmenter import VideoSegmenter

from .annotations import load_manifest, target_for_interval
from .splitter import DatasetSplitter


def prepare_dataset(manifest_path: Path, output: Path, config: AppConfig) -> dict:
    """Validate media and labels, detect duplicate contents, persist a fixed split."""
    manifest = load_manifest(manifest_path)
    splits = DatasetSplitter().split(manifest.records, config.runtime.seed)
    examples = []
    seen = set()
    for record in manifest.records:
        reader = VideoReader(record.video_path, config.runtime.ffprobe, config.runtime.ffmpeg)
        if reader.metadata.video_id in seen:
            raise ValueError("Duplicate video contents would leak across splits")
        seen.add(reader.metadata.video_id)
        if any(a.end > reader.metadata.duration + 1e-6 for a in record.annotations):
            raise ValueError(f"Annotation outside video: {record.video_id}")
        for segment in VideoSegmenter(config.video).split(reader.metadata):
            target = target_for_interval(record, segment.start, segment.end)
            if target is not None:
                examples.append(
                    {
                        "video_id": record.video_id,
                        "target": target,
                        "segment": segment.model_dump(mode="json"),
                        "metadata": reader.metadata.model_dump(mode="json"),
                    }
                )
    for name, ids in splits.items():
        if not any(e["video_id"] in ids for e in examples):
            raise ValueError(f"Partition {name} has no fully labelled windows")
    payload = {
        "schema_version": 1,
        "manifest": manifest.model_dump(mode="json"),
        "splits": splits,
        "examples": examples,
        "video_config": config.video.model_dump(),
    }
    payload["dataset_hash"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()
    payload["split_id"] = hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()
    save_json(output, payload)
    return payload


class CustomDataset(Dataset):
    """Load only one example's frames at a time; never pre-load entire videos."""

    def __init__(self, prepared: dict, split: str, config: AppConfig):
        validate_prepared(prepared)
        if prepared["video_config"] != config.video.model_dump():
            raise ValueError(
                "Prepared data video configuration differs from training configuration"
            )
        self.config = config
        ids = prepared["splits"][split]
        self.examples = [e for e in prepared["examples"] if e["video_id"] in ids]
        if not self.examples:
            raise ValueError(f"Empty dataset split: {split}")
        self.sampler = FrameSampler(config.video.frames_per_segment, config.video.image_size)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        example = self.examples[index]
        # Reuse validated metadata rather than hashing the whole video on every epoch.
        reader = VideoReader.from_metadata(
            VideoMetadata.model_validate(example["metadata"]), self.config.runtime.ffmpeg
        )
        segment = VideoSegment.model_validate(example["segment"])
        return self.sampler.sample(reader, segment), torch.tensor(
            example["target"], dtype=torch.float32
        )


def validate_prepared(prepared: dict, verify_sources: bool = False) -> None:
    """Reject modified split/labels; optionally detect changed source files before a run."""
    original = {k: v for k, v in prepared.items() if k not in ("dataset_hash", "split_id")}
    digest = hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
    if digest != prepared.get("dataset_hash"):
        raise ValueError("Prepared dataset changed; run prepare-dataset again")
    splits = prepared["splits"]
    split_id = hashlib.sha256(json.dumps(splits, sort_keys=True).encode()).hexdigest()
    if split_id != prepared.get("split_id"):
        raise ValueError("Split identity mismatch")
    all_ids = [identifier for ids in splits.values() for identifier in ids]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Video leakage between dataset partitions")
    if verify_sources:
        sources = {e["metadata"]["path"]: e["metadata"]["video_id"] for e in prepared["examples"]}
        for path, expected in sources.items():
            if content_hash(Path(path)) != expected:
                raise ValueError(f"Source video changed: {path}; prepare the dataset again")
