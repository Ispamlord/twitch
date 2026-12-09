"""Dataset quality summaries, reproducible snapshots and portable exports."""

import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from pydantic import Field

from video_highlight.core.config import StrictModel
from video_highlight.datasets.annotation_converter import AnnotationConverter
from video_highlight.datasets.annotation_document import AnnotationDocument
from video_highlight.datasets.annotation_repository import AnnotationRepository
from video_highlight.datasets.annotations import VideoRecord
from video_highlight.datasets.splitter import DatasetSplitter
from video_highlight.services.annotation_service import AnnotationService
from video_highlight.storage.json_store import save_json
from video_highlight.storage.library import Collection, LibraryVideo, VideoLibrary
from video_highlight.video.exporter import export_clip
from video_highlight.video.metadata import content_hash


class WarningThresholds(StrictModel):
    min_positive: int = Field(5, ge=0)
    min_negative: int = Field(5, ge=0)
    min_videos: int = Field(3, ge=1)
    max_streamer_share: float = Field(0.7, gt=0, le=1)
    max_class_share: float = Field(0.9, gt=0, le=1)


class DatasetService:
    def __init__(self, library: VideoLibrary, cache_dir: Path):
        self.library, self.cache_dir = library, cache_dir

    def statistics(
        self,
        identifiers: list[str],
        thresholds: WarningThresholds | None = None,
        segment_duration: float = 2,
    ) -> dict:
        records = [self.library.get(i) for i in identifiers]
        documents = [self.library.document(i) for i in identifiers]
        return self._statistics(
            records, documents, thresholds or WarningThresholds(), segment_duration
        )

    def _statistics(
        self,
        records: list[LibraryVideo],
        documents: list[AnnotationDocument],
        thresholds: WarningThresholds,
        segment_duration: float = 2,
    ) -> dict:
        summary = {
            "videos": len(records),
            "duration": 0.0,
            "reviewed_seconds": 0.0,
            "labelled_seconds": 0.0,
            "events": 0,
            "highlights_3_4": 0,
            "segments": 0,
            "labelled_segments": 0,
            "positive": 0,
            "negative": 0,
            "source_bytes": 0,
            "score_counts": {str(i): 0 for i in range(5)},
            "score_seconds": {str(i): 0.0 for i in range(5)},
        }
        categories = Counter()
        missing = []
        for record, document in zip(records, documents, strict=True):
            stats = AnnotationService(document).statistics()
            for key in ("duration", "reviewed_seconds", "labelled_seconds"):
                summary[key] += stats[key]
            confirmed = [a for a in document.annotations if a.status == "confirmed"]
            summary["events"] += len(confirmed)
            summary["highlights_3_4"] += sum(a.importance >= 3 for a in confirmed)
            for key in ("score_counts", "score_seconds"):
                for score in summary[key]:
                    summary[key][score] += stats[key][score]
            categories.update({k: v for k, v in stats["categories"].items() if v})
            rows = AnnotationConverter().convert(document, segment_duration=segment_duration)
            summary["segments"] += len(rows)
            summary["labelled_segments"] += sum(r["label_mask"] for r in rows)
            summary["positive"] += sum(r["binary_label"] == 1 for r in rows)
            summary["negative"] += sum(r["binary_label"] == 0 for r in rows)
            if record.path.exists():
                summary["source_bytes"] += record.path.stat().st_size
            else:
                missing.append(record.video_id)
        for field in ("streamer_id", "session_id", "game", "genre", "language"):
            summary[field] = dict(Counter(getattr(r, field) or "unknown" for r in records))
            summary[f"independent_{field}"] = len(
                {getattr(r, field) for r in records if getattr(r, field)}
            )
        summary["coverage_percent"] = (
            summary["labelled_seconds"] / summary["duration"] * 100 if summary["duration"] else 0
        )
        summary["categories"] = dict(categories)
        # Whole cache includes waveforms; indexed feature bytes are attributed separately.
        summary["global_cache_bytes"] = (
            sum(p.stat().st_size for p in self.cache_dir.rglob("*") if p.is_file())
            if self.cache_dir.exists()
            else 0
        )
        summary["dataset_feature_cache_bytes"] = 0
        summary["unindexed_feature_cache_bytes"] = 0
        selected = {r.video_id for r in records}
        for feature in self.cache_dir.glob("*.npy"):
            index = feature.with_suffix(".source.json")
            if not index.exists():
                summary["unindexed_feature_cache_bytes"] += feature.stat().st_size
            elif json.loads(index.read_text("utf-8"))["video_id"] in selected:
                summary["dataset_feature_cache_bytes"] += feature.stat().st_size
        summary["missing_files"] = missing
        warnings = []
        if summary["positive"] < thresholds.min_positive:
            warnings.append("Недостаточно положительных примеров")
        if summary["negative"] < thresholds.min_negative:
            warnings.append("Недостаточно отрицательных примеров")
        total = summary["positive"] + summary["negative"]
        if (
            total
            and max(summary["positive"], summary["negative"]) / total > thresholds.max_class_share
        ):
            warnings.append("Сильный дисбаланс бинарных меток")
        score_total = sum(summary["score_counts"].values())
        if (
            score_total
            and max(summary["score_counts"].values()) / score_total > thresholds.max_class_share
        ):
            warnings.append("Сильный дисбаланс оценок 0–4")
        if len(records) < thresholds.min_videos:
            warnings.append("Недостаточно независимых видеозаписей")
        named = [r.streamer_id for r in records if r.streamer_id]
        if (
            records
            and named
            and max(Counter(named).values()) / len(records) > thresholds.max_streamer_share
        ):
            warnings.append("Слишком высокая доля одного стримера")
        if not summary["events"]:
            warnings.append("Отсутствует разметка")
        if missing:
            warnings.append("Отсутствуют исходные файлы; восстановите пути")
        summary["warnings"] = warnings
        return summary

    def filter_records(self, identifiers: list[str], filters: dict) -> list:
        records = []
        for identifier in identifiers:
            record = self.library.get(identifier)
            if any(
                value and value.casefold() not in str(getattr(record, key)).casefold()
                for key, value in filters.items()
                if key in self.library.editable_fields
            ):
                continue
            document = self.library.document(identifier)
            if filters.get("category") and not any(
                filters["category"] in a.categories for a in document.annotations
            ):
                continue
            if filters.get("score") is not None and not any(
                a.importance == filters["score"] for a in document.annotations
            ):
                continue
            records.append(record)
        return records

    def snapshot(self, collection: Collection, config: dict, splits: dict | None = None) -> Path:
        """Create a new immutable-by-API snapshot, with no copied source videos."""
        identifier = uuid4().hex
        videos = []
        for video_id in collection.video_ids:
            record = self.library.get(video_id)
            if content_hash(record.path) != record.content_hash:
                raise ValueError("Source changed since library import")
            videos.append(
                {
                    "metadata": record.model_dump(mode="json"),
                    "annotations": self.library.document(video_id).model_dump(
                        mode="json", by_alias=True
                    ),
                }
            )
        # Connected components keep every known session, streamer and explicit group together.
        parents = list(range(len(videos)))

        def root(index):
            while parents[index] != index:
                index = parents[index]
            return index

        seen = {}
        for index, value in enumerate(videos):
            for kind, key in [
                ("group", value["annotations"].get("group_id")),
                ("session", value["metadata"]["session_id"]),
                ("streamer", value["metadata"]["streamer_id"]),
            ]:
                if key:
                    previous = seen.setdefault((kind, key), index)
                    parents[root(index)] = root(previous)
        groups = [
            VideoRecord(
                video_id=v["metadata"]["video_id"],
                video_path=v["metadata"]["path"],
                group_id=videos[root(index)]["metadata"]["video_id"],
            )
            for index, v in enumerate(videos)
        ]
        if splits is None:
            splits = (
                DatasetSplitter().split(groups, seed=config.get("runtime", {}).get("seed", 42))
                if len({r.group_id for r in groups}) >= 3
                else {"unassigned": list(collection.video_ids)}
            )
        assigned = [i for values in splits.values() for i in values]
        if len(assigned) != len(set(assigned)) or set(assigned) != set(collection.video_ids):
            raise ValueError("Split must cover every video exactly once")
        group_partitions = {}
        for partition, ids in splits.items():
            for record in groups:
                if record.video_id in ids:
                    previous = group_partitions.setdefault(record.group_id, partition)
                    if previous != partition:
                        raise ValueError("A source group crosses snapshot partitions")
        payload = {
            "schema_version": 1,
            "version_id": identifier,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "collection": collection.model_dump(mode="json"),
            "videos": videos,
            "config": config,
            "label_rule": config.get(
                "annotation_conversion",
                {
                    "segment_duration": 2,
                    "aggregation": "weighted",
                    "min_coverage": 1,
                    "binary_threshold": 0.5,
                },
            ),
            "grouping": "connected explicit group/session/streamer; unknown uses video ID",
            "splits": splits,
            "statistics": self._statistics(
                [LibraryVideo.model_validate(v["metadata"]) for v in videos],
                [AnnotationDocument.model_validate(v["annotations"]) for v in videos],
                WarningThresholds(),
            ),
        }
        payload["snapshot_hash"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()
        destination = self.library.collections_dir / "snapshots" / f"{identifier}.json"
        if destination.exists():
            raise FileExistsError(destination)
        save_json(destination, payload)
        return destination

    @staticmethod
    def read_snapshot(path: Path) -> dict:
        payload = json.loads(path.read_text("utf-8"))
        expected = payload.pop("snapshot_hash")
        actual = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        if actual != expected:
            raise ValueError("Snapshot modified after creation")
        return payload | {"snapshot_hash": expected}

    def export_dataset(
        self, identifiers: list[str], destination: Path, include_video: bool
    ) -> Path:
        """Export into a new directory. Paths of full exports remain portable."""
        if destination.exists():
            raise FileExistsError("Choose a new export directory")
        staging = destination.with_name(destination.name + ".partial-" + uuid4().hex)
        staging.mkdir(parents=True)
        videos = []
        try:
            for identifier in identifiers:
                record = self.library.get(identifier)
                document = self.library.document(identifier)
                folder = staging / identifier
                folder.mkdir()
                exported = record.model_dump(mode="json")
                if include_video:
                    source_path = folder / ("video" + record.path.suffix)
                    shutil.copy2(record.path, source_path)
                    if content_hash(source_path) != record.content_hash:
                        raise ValueError("Source changed during export")
                    relative = Path(identifier) / source_path.name
                    exported["path"] = relative.as_posix()
                    exported["original_path"] = relative.as_posix()
                    document.video_path = Path(source_path.name)
                else:
                    relative = record.path
                save_json(folder / "metadata.json", exported)
                AnnotationRepository().save(folder / "annotations.json", document)
                videos.append(
                    {
                        "video_path": str(relative),
                        "metadata": exported,
                        "annotations_path": (Path(identifier) / "annotations.json").as_posix(),
                    }
                )
            save_json(
                staging / "manifest.json",
                {"schema_version": 1, "includes_video": include_video, "videos": videos},
            )
            os.replace(staging, destination)
        except Exception:
            # Failed exports are kept explicitly as .partial for diagnosis; never look complete.
            raise
        return destination

    def export_annotation_clip(
        self, video_id: str, annotation_id: str, destination: Path, ffmpeg: str
    ) -> Path:
        record = self.library.get(video_id)
        document = self.library.document(video_id)
        annotation = next(a for a in document.annotations if a.id == annotation_id)
        return export_labelled_clip(
            record.path,
            annotation,
            video_id,
            destination,
            ffmpeg,
            record.game,
            record.genre,
            record.language,
        )


def export_labelled_clip(
    source, annotation, video_id, destination, ffmpeg, game="", genre="", language=""
) -> Path:
    if destination.with_suffix(".json").exists():
        raise FileExistsError("Clip metadata already exists")
    export_clip(source, destination, annotation.start, annotation.end, ffmpeg)
    save_json(
        destination.with_suffix(".json"),
        {
            "clip_id": uuid4().hex,
            "video_id": video_id,
            "annotation_id": annotation.id,
            "source_start": annotation.start,
            "source_end": annotation.end,
            "clip_start": 0,
            "clip_end": annotation.duration,
            "importance": annotation.importance,
            "categories": annotation.categories,
            "description": annotation.description,
            "reason": annotation.reason,
            "game": game,
            "genre": genre,
            "language": language,
        },
    )
    return destination
