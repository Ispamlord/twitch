"""Explicit overlap aggregation, union coverage masks and legacy Trainer export."""

import math
from typing import Literal

from video_highlight.core.entities import SegmentAnnotation

from .annotation_document import AnnotationDocument, union_ranges
from .annotations import VideoRecord


class AnnotationConverter:
    """Only confirmed manual annotations contribute labels; predictions are excluded."""

    def convert(
        self,
        document: AnnotationDocument,
        segment_duration: float = 2,
        aggregation: Literal["max", "weighted", "largest_overlap"] = "weighted",
        min_coverage: float = 1.0,
        threshold: float = 0.5,
    ) -> list[dict]:
        if (
            not all(math.isfinite(v) for v in (segment_duration, min_coverage, threshold))
            or segment_duration <= 0
            or not 0 < min_coverage <= 1
            or not 0 <= threshold <= 1
        ):
            raise ValueError("Некорректные параметры преобразования")
        if aggregation not in ("max", "weighted", "largest_overlap"):
            raise ValueError("Неизвестный способ агрегации")
        annotations = [a for a in document.annotations if a.status == "confirmed"]
        result, index = [], 0
        while index * segment_duration < document.duration:
            start = index * segment_duration
            end = min(document.duration, start + segment_duration)
            overlaps = [(a, max(0, min(a.end, end) - max(a.start, start))) for a in annotations]
            overlaps = [(a, length) for a, length in overlaps if length > 0]
            coverage = sum(
                b - a
                for a, b in union_ranges(
                    [(max(start, a.start), min(end, a.end)) for a, _ in overlaps]
                )
            ) / (end - start)
            # Fully annotated is retained only for explicit legacy manifests.
            effective_coverage = 1.0 if document.fully_annotated else coverage
            mask = effective_coverage + 1e-8 >= min_coverage
            score = None
            if mask:
                if not overlaps:
                    score = 0.0
                elif aggregation == "max":
                    score = max(a.importance for a, _ in overlaps) / 4
                elif aggregation == "largest_overlap":
                    score = max(overlaps, key=lambda pair: pair[1])[0].importance / 4
                else:
                    # Average active annotations on each elementary interval, then integrate.
                    bounds = sorted(
                        {
                            start,
                            end,
                            *[max(start, a.start) for a, _ in overlaps],
                            *[min(end, a.end) for a, _ in overlaps],
                        }
                    )
                    integral, covered = 0.0, 0.0
                    for left, right in zip(bounds, bounds[1:]):
                        active = [
                            a.importance / 4
                            for a, _ in overlaps
                            if a.start < right and a.end > left
                        ]
                        if active:
                            integral += (right - left) * sum(active) / len(active)
                            covered += right - left
                    denominator = end - start if document.fully_annotated else covered
                    score = integral / denominator if denominator else 0.0
            result.append(
                {
                    "start": start,
                    "end": end,
                    "target": score,
                    "label_mask": mask,
                    "coverage": coverage,
                    "binary_label": int(score >= threshold) if mask else None,
                    "categories": sorted({c for a, _ in overlaps for c in a.categories}),
                }
            )
            index += 1
        return result

    def to_record(self, document: AnnotationDocument, **options) -> VideoRecord:
        """Non-overlapping labelled windows are accepted by existing prepare-dataset/Trainer."""
        rows = self.convert(document, **options)
        annotations = [
            SegmentAnnotation(
                start=r["start"],
                end=r["end"],
                importance=r["target"] * 4,
                categories=r["categories"],
            )
            for r in rows
            if r["label_mask"]
        ]
        return VideoRecord(
            video_id=document.video_id,
            video_path=document.video_path,
            group_id=document.group_id,
            annotations=annotations,
        )

    def export_bundle(self, documents, manifest_path, config, **options) -> dict:
        """Write masks and provenance, then prepare a Trainer dataset for >=3 groups."""
        import yaml

        from video_highlight.datasets.annotations import DatasetManifest
        from video_highlight.datasets.custom import prepare_dataset
        from video_highlight.storage.json_store import save_json
        from video_highlight.video.metadata import probe

        records, audits = [], []
        hashes = set()
        for document in documents:
            metadata = probe(document.video_path, config.runtime.ffprobe)
            if metadata.video_id in hashes:
                raise ValueError("Одинаковые исходные видео нельзя включать несколько раз")
            hashes.add(metadata.video_id)
            if abs(metadata.duration - document.duration) > 0.1:
                raise ValueError("Длительность видео изменилась; проверьте разметку")
            records.append(self.to_record(document, **options))
            audits.append(
                {
                    "document": document.model_dump(mode="json"),
                    "segments": self.convert(document, **options),
                }
            )
        manifest = DatasetManifest(records=records)
        save_json(manifest_path, manifest.model_dump(mode="json"))
        save_json(
            manifest_path.with_suffix(".segments.json"), {"options": options, "videos": audits}
        )
        training_config = config.model_copy(deep=True)
        duration = options.get("segment_duration", 2)
        from video_highlight.core.config import VideoConfig

        training_config.video = VideoConfig.model_validate(
            training_config.video.model_dump()
            | {
                "segment_duration": duration,
                "stride": duration,
                "min_segment_duration": min(0.5, duration),
            }
        )
        manifest_path.with_suffix(".yaml").write_text(
            yaml.safe_dump(training_config.model_dump(mode="json"), allow_unicode=True), "utf-8"
        )
        groups = {record.group_id or record.video_id for record in records}
        prepared_path = None
        if len(groups) >= 3:
            prepared_path = manifest_path.with_suffix(".prepared.json")
            prepare_dataset(manifest_path, prepared_path, training_config)
        rows = [row for audit in audits for row in audit["segments"]]
        return {
            "videos": len(documents),
            "labelled": sum(r["label_mask"] for r in rows),
            "positive": sum(r["binary_label"] == 1 for r in rows),
            "negative": sum(r["binary_label"] == 0 for r in rows),
            "prepared_path": str(prepared_path) if prepared_path else None,
        }
