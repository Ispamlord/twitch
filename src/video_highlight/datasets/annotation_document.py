"""Versioned editing document. Overlap is legal; unknown time is never negative."""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from video_highlight.core.config import StrictModel
from video_highlight.core.entities import Interval, SegmentAnnotation

DEFAULT_CATEGORIES = dict(
    zip(
        [
            "achievement",
            "spectacular",
            "difficult",
            "victory",
            "defeat",
            "unexpected_event",
            "mistake",
            "funny_moment",
            "emotional_reaction",
            "conversation",
            "story",
            "gameplay",
            "idle",
            "loading",
            "other",
        ],
        [
            "Игровое достижение",
            "Зрелищный момент",
            "Сложная ситуация",
            "Победа",
            "Поражение",
            "Неожиданное событие",
            "Ошибка игрока",
            "Смешная ситуация",
            "Эмоциональная реакция",
            "Интересный разговор",
            "Сюжетное событие",
            "Обычный игровой процесс",
            "Бездействие",
            "Загрузка",
            "Другое",
        ],
        strict=True,
    )
)


class PlaybackState(StrictModel):
    position: float = Field(0, ge=0)
    speed: Literal[0.5, 1.0, 2.0, 4.0] = 1.0


class AnnotationDocument(StrictModel):
    """Editable v2 document, retaining legacy fields without destructive migration."""

    schema_version: Literal[2] = 2
    video_id: str
    video_path: Path
    duration: float = Field(gt=0)
    group_id: str | None = None
    fully_annotated: bool = False
    playback_state: PlaybackState = Field(default_factory=PlaybackState)
    reviewed_ranges: list[Interval] = Field(default_factory=list)
    annotations: list[SegmentAnnotation] = Field(default_factory=list)
    predictions: list[SegmentAnnotation] = Field(default_factory=list)
    categories: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_CATEGORIES))
    workspace: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_document(self):
        if self.playback_state.position > self.duration + 0.001:
            raise ValueError("Позиция просмотра выходит за границы видео")
        items = self.annotations + self.predictions
        if len({a.id for a in items}) != len(items):
            raise ValueError("Идентификаторы разметки должны быть уникальными")
        for value in [*items, *self.reviewed_ranges]:
            if value.end > self.duration + 1e-6:
                raise ValueError("Интервал выходит за границы видео")
        for annotation in items:
            if annotation.context_end is not None and annotation.context_end > self.duration:
                raise ValueError("Контекст выходит за границы видео")
        return self


def union_ranges(ranges: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Union of half-open intervals, with no double counting."""
    merged: list[tuple[float, float]] = []
    for start, end in sorted(ranges):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def uncovered(
    start: float, end: float, ranges: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Return only gaps inside the specified range."""
    cursor, gaps = start, []
    for left, right in union_ranges(ranges):
        left, right = max(start, left), min(end, right)
        if right <= cursor or left >= end:
            continue
        if left > cursor:
            gaps.append((cursor, left))
        cursor = max(cursor, right)
    if cursor < end:
        gaps.append((cursor, end))
    return gaps
