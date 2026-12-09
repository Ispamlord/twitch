"""Strict, serializable configuration; unknown fields are errors."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)


class RuntimeConfig(StrictModel):
    device: str = "auto"
    batch_size: int = Field(4, ge=1)
    seed: int = 42
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"


class VideoConfig(StrictModel):
    segment_duration: float = Field(2, gt=0)
    stride: float = Field(2, gt=0)
    min_segment_duration: float = Field(0.5, gt=0)
    frames_per_segment: int = Field(16, ge=1)
    image_size: int = Field(224, ge=16)
    sample_rate: int = Field(16000, ge=1000)

    @model_validator(mode="after")
    def valid_tail(self):
        if self.min_segment_duration > self.segment_duration:
            raise ValueError("min_segment_duration must not exceed segment_duration")
        return self


class ModelConfig(StrictModel):
    name: Literal["resnet_lstm"] = "resnet_lstm"
    pretrained: bool = True
    freeze_encoder: bool = True
    hidden_size: int = Field(256, ge=1)
    num_layers: int = Field(2, ge=1)
    dropout: float = Field(0.2, ge=0, lt=1)
    bidirectional: bool = False


class TrainingConfig(StrictModel):
    epochs: int = Field(20, ge=1)
    batch_size: int = Field(4, ge=1)
    learning_rate: float = Field(0.0001, gt=0)
    weight_decay: float = Field(0.0001, ge=0)
    early_stopping_patience: int = Field(5, ge=1)
    gradient_accumulation_steps: int = Field(1, ge=1)
    gradient_clip: float = Field(1, gt=0)
    mixed_precision: bool = False
    loss: Literal["bce", "mse", "huber"] = "bce"


class HighlightConfig(StrictModel):
    score_threshold: float = Field(0.6, ge=0, le=1)
    min_duration: float = Field(4, gt=0)
    max_duration: float = Field(60, gt=0)
    merge_gap: float = Field(2, ge=0)
    padding_before: float = Field(3, ge=0)
    padding_after: float = Field(3, ge=0)
    smoothing_window: int = Field(1, ge=1)
    top_n: int | None = Field(None, ge=1)
    total_duration: float | None = Field(None, gt=0)

    @model_validator(mode="after")
    def valid_duration(self):
        if self.min_duration > self.max_duration:
            raise ValueError("min_duration must not exceed max_duration")
        return self


class StorageConfig(StrictModel):
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    cache_dir: Path = Path("data/features")


class AppConfig(StrictModel):
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    highlights: HighlightConfig = Field(default_factory=HighlightConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)


def load_config(path: Path | None = None) -> AppConfig:
    """Load YAML. Relative paths are relative to the working directory."""
    return (
        AppConfig.model_validate(yaml.safe_load(path.read_text("utf-8")) or {})
        if path
        else AppConfig()
    )
