"""Domain values use seconds and explicit score scales."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import AliasChoices, Field, model_validator

from .config import StrictModel


class Interval(StrictModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self):
        if self.end <= self.start:
            raise ValueError("end must be greater than start")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start


class VideoMetadata(StrictModel):
    video_id: str
    path: Path
    duration: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0)
    codec: str
    has_audio: bool
    sample_rate: int | None = None


class VideoSegment(Interval):
    segment_id: str
    video_id: str
    source: Path | None = None


class SegmentAnnotation(Interval):
    id: str = Field(
        default_factory=lambda: str(uuid4()),
        validation_alias=AliasChoices("id", "annotation_id"),
        serialization_alias="annotation_id",
    )
    video_id: str | None = None
    importance: float = Field(ge=0, le=4)
    category: Literal[
        "gameplay",
        "emotional_reaction",
        "funny_moment",
        "conversation",
        "unexpected_event",
        "neutral",
        "other",
    ] = "other"
    annotator_id: str = "local"
    comment: str = ""
    categories: list[str] = Field(default_factory=list)
    description: str = ""
    reason: str = ""
    climax_time: float | None = None
    context_start: float | None = Field(None, ge=0)
    context_end: float | None = Field(None, ge=0)
    source: str = "manual"
    status: Literal["confirmed", "proposed", "rejected"] = "confirmed"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def validate_context(self):
        if self.climax_time is not None and not self.start <= self.climax_time <= self.end:
            raise ValueError("Кульминация должна находиться внутри фрагмента")
        if self.context_start is not None and self.context_start > self.start:
            raise ValueError("Начало контекста должно предшествовать событию")
        if self.context_end is not None and self.context_end < self.end:
            raise ValueError("Конец контекста должен следовать за событием")
        if len(set(self.categories)) != len(self.categories):
            raise ValueError("Категории не должны повторяться")
        return self


class SegmentPrediction(Interval):
    segment_id: str
    score: float = Field(ge=0, le=1)
    model_id: str
    model_version: str


class Highlight(Interval):
    video_id: str
    score: float = Field(ge=0, le=1)
    segment_ids: list[str]
    exported_path: Path | None = None


class ExperimentResult(StrictModel):
    experiment_id: str
    architecture: str
    config: dict
    weights_version: str
    dataset_version: str
    split_id: str
    seed: int
    metrics: dict[str, float | None]
    training_seconds: float = 0
    inference_seconds: float = 0
    device: str
    ram_bytes: int | None = None
    vram_bytes: int | None = None
