"""Local video library. Content-addressed records never modify source media."""

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import Field

from video_highlight.core.config import StrictModel
from video_highlight.core.entities import VideoMetadata
from video_highlight.datasets.annotation_document import AnnotationDocument
from video_highlight.datasets.annotation_repository import AnnotationRepository
from video_highlight.storage.json_store import save_json
from video_highlight.video.metadata import content_hash, probe


class LibraryVideo(VideoMetadata):
    """Editable research metadata alongside the verified technical metadata."""

    content_hash: str
    original_path: Path
    storage_mode: Literal["reference", "copy"] = "reference"
    streamer_id: str = ""
    session_id: str = ""
    platform: str = ""
    game: str = ""
    genre: str = ""
    language: str = ""
    content_type: str = ""
    has_facecam: bool | None = None
    has_microphone: bool | None = None
    source_url: str = ""
    usage_permission: str = ""
    added_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    annotation_status: Literal["not_started", "in_progress", "completed"] = "not_started"


class Collection(StrictModel):
    id: str
    name: str = Field(min_length=1)
    video_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class VideoLibrary:
    """One folder per source hash; collections reference IDs rather than copying media."""

    editable_fields = {
        "streamer_id",
        "session_id",
        "platform",
        "game",
        "genre",
        "language",
        "content_type",
        "has_facecam",
        "has_microphone",
        "source_url",
        "usage_permission",
        "annotation_status",
    }

    def __init__(self, data_dir: Path, ffprobe: str = "ffprobe"):
        self.data_dir = data_dir.resolve()
        self.root = self.data_dir / "library"
        self.collections_dir = self.data_dir / "datasets"
        self.ffprobe = ffprobe
        self.repository = AnnotationRepository()

    def folder(self, identifier: str) -> Path:
        if not identifier or any(c not in "0123456789abcdef-" for c in identifier):
            raise ValueError("Invalid library identifier")
        return self.root / identifier

    def annotation_path(self, identifier: str) -> Path:
        return self.folder(identifier) / "annotations.json"

    def get(self, identifier: str) -> LibraryVideo:
        record = LibraryVideo.model_validate_json(
            (self.folder(identifier) / "metadata.json").read_text("utf-8")
        )
        if record.annotation_status == "not_started":
            document = self.repository.load(self.annotation_path(identifier))
            if document.annotations or document.reviewed_ranges:
                record.annotation_status = "in_progress"
        return record

    def videos(self) -> list[LibraryVideo]:
        return [self.get(identifier) for identifier in self.identifiers()]

    def identifiers(self) -> list[str]:
        """List IDs without deserializing potentially large annotation documents."""
        return [p.parent.name for p in sorted(self.root.glob("*/metadata.json"))]

    def add(self, source: Path, mode: Literal["reference", "copy"] = "reference") -> LibraryVideo:
        if mode not in ("reference", "copy"):
            raise ValueError("Unknown storage mode")
        metadata = probe(source, self.ffprobe)
        folder = self.folder(metadata.video_id)
        if (folder / "metadata.json").exists():
            existing = self.get(metadata.video_id)
            return (
                self.relink(existing.video_id, source) if not existing.path.exists() else existing
            )
        folder.mkdir(parents=True, exist_ok=True)
        path = metadata.path
        if mode == "copy":
            path = folder / ("video" + metadata.path.suffix.lower())
            temporary = path.with_suffix(path.suffix + ".partial")
            try:
                shutil.copy2(metadata.path, temporary)
                if content_hash(temporary) != metadata.video_id:
                    raise ValueError("Source changed while copying")
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        record = LibraryVideo(
            **(metadata.model_dump() | {"path": path}),
            content_hash=metadata.video_id,
            original_path=metadata.path,
            storage_mode=mode,
        )
        legacy = self.data_dir / "annotations" / f"{record.video_id}.json"
        document = (
            self.repository.load(legacy)
            if legacy.exists()
            else AnnotationDocument(
                video_id=record.video_id, video_path=record.path, duration=record.duration
            )
        )
        document.video_path = path
        self.repository.save(self.annotation_path(record.video_id), document)
        save_json(folder / "metadata.json", record.model_dump(mode="json"))
        return record

    def update(self, identifiers: list[str], changes: dict) -> list[LibraryVideo]:
        if set(changes) - self.editable_fields:
            raise ValueError("Only research metadata may be edited")
        records = [
            LibraryVideo.model_validate(self.get(i).model_dump() | changes) for i in identifiers
        ]
        for record in records:
            save_json(
                self.folder(record.video_id) / "metadata.json", record.model_dump(mode="json")
            )
        return records

    def relink(self, identifier: str, source: Path) -> LibraryVideo:
        record = self.get(identifier)
        metadata = probe(source, self.ffprobe)
        if metadata.video_id != record.content_hash:
            raise ValueError("Replacement file has different contents; annotation was not moved")
        record.path = metadata.path
        record.storage_mode = "reference"
        document = self.document(identifier)
        document.video_path = metadata.path
        self.repository.save(self.annotation_path(identifier), document)
        save_json(self.folder(identifier) / "metadata.json", record.model_dump(mode="json"))
        return record

    def document(self, identifier: str) -> AnnotationDocument:
        record = self.get(identifier)
        document = self.repository.load(self.annotation_path(identifier))
        if document.video_id != identifier or abs(document.duration - record.duration) > 0.1:
            raise ValueError("Library annotation does not match source metadata")
        document.video_path = record.path
        return document

    def collections(self) -> list[Collection]:
        return [
            Collection.model_validate_json(p.read_text("utf-8"))
            for p in sorted(self.collections_dir.glob("*.json"))
        ]

    def save_collection(self, collection: Collection) -> None:
        import uuid

        uuid.UUID(collection.id)
        if len(set(collection.video_ids)) != len(collection.video_ids):
            raise ValueError("Duplicate video in collection")
        for identifier in collection.video_ids:
            self.get(identifier)
        save_json(
            self.collections_dir / f"{collection.id}.json", collection.model_dump(mode="json")
        )

    def import_bundle(self, directory: Path) -> list[LibraryVideo]:
        """Import a portable export without duplicating media; resolve relative paths."""
        manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
        if manifest.get("schema_version") != 1:
            raise ValueError("Unsupported bundle schema")
        records = []
        root = directory.resolve()
        for item in manifest["videos"]:
            video = (root / item["video_path"]).resolve()
            if not video.is_relative_to(root):
                raise ValueError("Bundle path escapes export directory")
            annotation_path = (root / item["annotations_path"]).resolve()
            if not annotation_path.is_relative_to(root):
                raise ValueError("Annotation path escapes export directory")
            if content_hash(video) != item["metadata"]["content_hash"]:
                raise ValueError("Bundle video content hash mismatch")
            if item["metadata"]["video_id"] != item["metadata"]["content_hash"]:
                raise ValueError("Bundle video ID must match content hash")
            document = self.repository.load(annotation_path)
            if document.video_id != item["metadata"]["video_id"]:
                raise ValueError("Bundle annotation belongs to another video")
            # Existing local annotation is preserved rather than silently overwritten.
            identifier = item["metadata"]["video_id"]
            existed = (self.folder(identifier) / "metadata.json").exists()
            record = self.add(video)
            if not existed:
                if abs(document.duration - record.duration) > 0.1:
                    raise ValueError("Bundle annotation duration differs from video")
                document.video_path = record.path
                self.repository.save(self.annotation_path(record.video_id), document)
                record = self.update(
                    [record.video_id], {key: item["metadata"][key] for key in self.editable_fields}
                )[0]
            records.append(record)
        return records
