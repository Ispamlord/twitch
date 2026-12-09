import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from video_highlight.core.entities import SegmentAnnotation
from video_highlight.datasets.annotation_converter import AnnotationConverter
from video_highlight.datasets.annotation_document import AnnotationDocument
from video_highlight.datasets.annotation_repository import AnnotationRepository
from video_highlight.datasets.annotations import target_for_interval
from video_highlight.services.annotation_service import AnnotationService
from video_highlight.storage.json_store import save_json


def document(**updates):
    return AnnotationDocument(video_id="test", video_path=Path("test.mp4"), duration=100, **updates)


def test_v2_validation_and_roundtrip():
    annotation = SegmentAnnotation(
        start=1,
        end=3,
        importance=4,
        categories=["gameplay", "victory"],
        description="Победа",
        reason="Сложный раунд",
        context_start=0,
        context_end=4,
        climax_time=2,
    )
    doc = document(annotations=[annotation])
    assert AnnotationDocument.model_validate_json(doc.model_dump_json()) == doc
    for change in ({"climax_time": 4}, {"context_start": 2}, {"context_end": 2}):
        with pytest.raises(ValidationError):
            SegmentAnnotation.model_validate(annotation.model_dump() | change)
    with pytest.raises(ValidationError):
        document(annotations=[SegmentAnnotation(start=90, end=101, importance=0)])
    assert annotation.id and annotation.created_at.tzinfo is not None


def test_repository_migration_backup_and_failure(tmp_path, monkeypatch):
    old = {
        "records": [
            {
                "video_id": "v",
                "video_path": "v.mp4",
                "group_id": "session",
                "fully_annotated": True,
                "annotations": [
                    {
                        "start": 1,
                        "end": 3,
                        "importance": 4,
                        "category": "gameplay",
                        "comment": "legacy comment",
                        "annotator_id": "person",
                    }
                ],
            }
        ]
    }
    source = tmp_path / "legacy.json"
    save_json(source, old)
    repo = AnnotationRepository()
    migrated = repo.load(source, duration=100)
    assert (
        migrated.annotations[0].comment == migrated.annotations[0].description == "legacy comment"
    )
    assert migrated.annotations[0].categories == ["gameplay"]
    assert migrated.fully_annotated and migrated.group_id == "session"
    output = tmp_path / "v2.json"
    repo.save(output, migrated)
    original = output.read_bytes()
    migrated.playback_state.position = 50
    repo.save(output, migrated)
    assert output.with_suffix(".json.bak").read_bytes() == original
    assert repo.load(output).playback_state.position == 50
    assert json.loads(source.read_text()) == old
    before = output.read_bytes()

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr("video_highlight.datasets.annotation_repository.save_json", fail)
    with pytest.raises(OSError):
        repo.save(output, migrated)
    assert output.read_bytes() == before


def test_edit_history_fill_and_coverage():
    service = AnnotationService(document())
    value = SegmentAnnotation(start=10, end=20, importance=4)
    service.put(value)
    service.put(SegmentAnnotation.model_validate(value.model_dump() | {"description": "edit"}))
    assert service.undo() and service.document.annotations[0].description == ""
    assert service.redo() and service.document.annotations[0].description == "edit"
    duplicate = service.copy(value.id)
    assert duplicate.id != value.id
    assert service.statistics()["labelled_seconds"] == 10
    with pytest.raises(ValueError):
        service.fill_preview(0, 30)
    service.mark_reviewed(0, 30)
    assert service.fill_preview(0, 30) == [(0, 10), (20, 30)]
    service.fill(0, 30, 0)
    assert service.statistics()["coverage_percent"] == 30
    assert service.statistics()["score_seconds"]["0"] == 20
    assert service.statistics()["reviewed_seconds"] == 30
    service.delete(duplicate.id)
    assert all(a.id != duplicate.id for a in service.document.annotations)
    assert service.undo()


def test_overlap_aggregation_and_unknown_mask():
    doc = document(
        annotations=[
            SegmentAnnotation(start=0, end=2, importance=4, categories=["a"]),
            SegmentAnnotation(start=1, end=3, importance=0, categories=["b"]),
        ],
        predictions=[SegmentAnnotation(start=4, end=6, importance=4, status="proposed")],
    )
    converter = AnnotationConverter()
    rows = converter.convert(doc, segment_duration=2)
    assert rows[0]["target"] == pytest.approx(0.75)
    assert rows[0]["coverage"] == 1
    assert rows[0]["categories"] == ["a", "b"]
    assert rows[1]["target"] is None and rows[1]["coverage"] == 0.5
    assert rows[2]["target"] is None  # predictions never become training labels
    assert converter.convert(doc, aggregation="max")[0]["target"] == 1
    assert converter.convert(doc, aggregation="largest_overlap")[0]["target"] == 1
    assert converter.convert(doc, min_coverage=0.5)[1]["target"] == 0
    record = converter.to_record(doc)
    assert target_for_interval(record, 0, 2) == 0.75
    assert target_for_interval(record, 2, 4) is None


def test_reviewed_is_not_negative():
    doc = document(reviewed_ranges=[{"start": 0, "end": 100}])
    assert not any(row["label_mask"] for row in AnnotationConverter().convert(doc))


def test_time_format_and_parse():
    from video_highlight.video.playback_controller import format_time, parse_time

    assert format_time(10 * 3600 + 2.123) == "10:00:02.123"
    assert parse_time("10:00:02.123") == 36002.123
    for value in ("10", "00:61:01", "-1:00:00", "00:00:nan"):
        with pytest.raises(ValueError):
            parse_time(value)
