"""Validated annotations with explicit coverage and provenance."""

import json
from pathlib import Path

from pydantic import Field, model_validator

from video_highlight.core.config import StrictModel
from video_highlight.core.entities import SegmentAnnotation


class VideoRecord(StrictModel):
    video_id: str
    video_path: Path
    group_id: str | None = None
    fully_annotated: bool = False
    annotations: list[SegmentAnnotation] = Field(default_factory=list)

    @model_validator(mode="after")
    def no_ambiguous_overlap(self):
        ordered = sorted(self.annotations, key=lambda a: a.start)
        if any(a.end > b.start for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Overlapping annotations: aggregate annotators before import")
        return self


class DatasetManifest(StrictModel):
    version: str = "1"
    records: list[VideoRecord]

    @model_validator(mode="after")
    def unique_sources(self):
        ids = [r.video_id for r in self.records]
        paths = [r.video_path.resolve() for r in self.records]
        if len(set(ids)) != len(ids) or len(set(paths)) != len(paths):
            raise ValueError("Duplicate video ID or source path")
        return self


def load_manifest(path: Path) -> DatasetManifest:
    """Resolve video paths relative to the manifest file."""
    value = json.loads(path.read_text("utf-8"))
    for record in value["records"]:
        source = Path(record["video_path"])
        record["video_path"] = source if source.is_absolute() else path.parent / source
    return DatasetManifest.model_validate(value)


def target_for_interval(record: VideoRecord, start: float, end: float) -> float | None:
    """Duration-weighted soft label; partially unlabelled windows are excluded."""
    covered = weighted = 0.0
    for annotation in record.annotations:
        if annotation.status != "confirmed":
            continue
        overlap = max(0, min(end, annotation.end) - max(start, annotation.start))
        covered += overlap
        weighted += overlap * annotation.importance / 4
    if not record.fully_annotated and covered < end - start - 1e-8:
        return None
    return weighted / (end - start)
