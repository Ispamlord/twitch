"""Atomic annotation persistence with a previous-version backup and v1 migration."""

import json
from pathlib import Path

from video_highlight.storage.json_store import save_json

from .annotation_document import AnnotationDocument


class AnnotationRepository:
    """File I/O is called by a serial background executor, never the UI paint path."""

    def save(self, path: Path, document: AnnotationDocument) -> None:
        validated = AnnotationDocument.model_validate(document.model_dump(mode="json"))
        for annotation in [*validated.annotations, *validated.predictions]:
            if annotation.video_id not in (None, validated.video_id):
                raise ValueError("Annotation belongs to another video")
            annotation.video_id = validated.video_id
        if path.exists():
            previous = json.loads(path.read_text("utf-8"))
            # Never replace a good backup with unreadable JSON.
            save_json(path.with_suffix(path.suffix + ".bak"), previous)
        save_json(path, validated.model_dump(mode="json", by_alias=True))

    def load(
        self, path: Path, *, duration: float | None = None, video_id: str | None = None
    ) -> AnnotationDocument:
        value = json.loads(path.read_text("utf-8-sig"))
        if value.get("schema_version") == 2:
            source = Path(value["video_path"])
            value["video_path"] = source if source.is_absolute() else path.parent / source
            return AnnotationDocument.model_validate(value)
        if "schema_version" in value:
            raise ValueError("Неизвестная версия разметки")
        records = value.get("records", [value])
        if video_id is not None:
            records = [r for r in records if r["video_id"] == video_id]
        if len(records) != 1 or duration is None:
            raise ValueError("Для миграции v1 выберите одну запись и укажите длительность видео")
        record = dict(records[0])
        source = Path(record["video_path"])
        record["video_path"] = source if source.is_absolute() else path.parent / source
        for annotation in record.get("annotations", []):
            annotation.setdefault("categories", [annotation.get("category", "other")])
            annotation.setdefault("description", annotation.get("comment", ""))
        return AnnotationDocument(duration=duration, **record)
