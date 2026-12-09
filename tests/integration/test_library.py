import json
import shutil
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import pytest

from video_highlight.core.config import AppConfig
from video_highlight.core.entities import SegmentAnnotation
from video_highlight.services.annotation_service import AnnotationService
from video_highlight.services.dataset_service import DatasetService, WarningThresholds
from video_highlight.storage.library import Collection, VideoLibrary
from video_highlight.video.metadata import content_hash, probe


@pytest.fixture
def sources(tmp_path, media_tools):
    paths = []
    for color in ("red", "green", "blue"):
        path = tmp_path / f"{color}.mp4"
        subprocess.run(
            [
                media_tools["ffmpeg"],
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=64x48:r=10:d=6",
                "-c:v",
                "libx264",
                str(path),
            ],
            check=True,
            capture_output=True,
        )
        paths.append(path)
    return paths


def test_reference_copy_deduplicate_relink(tmp_path, media_tools, sources):
    library = VideoLibrary(tmp_path / "data", media_tools["ffprobe"])
    original_hash = content_hash(sources[0])
    record = library.add(sources[0])
    assert record.path == sources[0]
    assert not list(library.folder(record.video_id).glob("*.mp4"))
    duplicate = tmp_path / "duplicate.mp4"
    shutil.copy2(sources[0], duplicate)
    assert library.add(duplicate, "copy").video_id == record.video_id
    copied = library.add(sources[1], "copy")
    assert copied.path != sources[1] and copied.path.is_file()
    sources[0].rename(tmp_path / "moved.mp4")
    with pytest.raises(ValueError, match="different contents"):
        library.relink(record.video_id, sources[2])
    restored = library.relink(record.video_id, tmp_path / "moved.mp4")
    assert library.document(restored.video_id).video_path == restored.path
    assert content_hash(restored.path) == original_hash
    assert len(library.videos()) == 2
    with pytest.raises(ValueError):
        library.update([record.video_id], {"duration": 100})


def populate(library, sources):
    ids = []
    for source in sources:
        record = library.add(source)
        ids.append(record.video_id)
        document = library.document(record.video_id)
        service = AnnotationService(document)
        service.mark_reviewed(0, 5)
        service.put(SegmentAnnotation(start=0, end=2, importance=0, categories=["idle"]))
        service.put(SegmentAnnotation(start=2, end=4, importance=4, categories=["victory"]))
        # Overlap must not inflate total coverage or number of training windows.
        service.put(SegmentAnnotation(start=3, end=4, importance=3, categories=["victory"]))
        library.repository.save(library.annotation_path(record.video_id), service.document)
    library.update(
        ids, {"game": "Game A", "genre": "FPS", "language": "ru", "streamer_id": "alice"}
    )
    return ids


def test_collections_statistics_filters_and_snapshot(tmp_path, media_tools, sources):
    library = VideoLibrary(tmp_path / "data", media_tools["ffprobe"])
    ids = populate(library, sources)
    collection = Collection(id=str(uuid4()), name="Coursework", video_ids=ids)
    library.save_collection(collection)
    other = Collection(id=str(uuid4()), name="Russian", video_ids=ids[:1])
    library.save_collection(other)
    service = DatasetService(library, tmp_path / "cache")
    stats = service.statistics(ids)
    assert stats["duration"] == 18
    assert stats["reviewed_seconds"] == 15
    assert stats["labelled_seconds"] == 12
    assert stats["events"] == 9
    assert stats["segments"] == 9 and stats["labelled_segments"] == 6
    assert stats["positive"] == stats["negative"] == 3
    assert stats["independent_streamer_id"] == 1
    import torch

    from video_highlight.features.cache import FeatureCache

    cache = FeatureCache(tmp_path / "cache")
    cache.put("indexed", torch.ones(2, 4))
    cache.record_source("indexed", ids[0])
    cache.put("legacy", torch.ones(2, 4))
    sizes = service.statistics(ids)
    assert sizes["dataset_feature_cache_bytes"] == (tmp_path / "cache/indexed.npy").stat().st_size
    assert sizes["unindexed_feature_cache_bytes"] == (tmp_path / "cache/legacy.npy").stat().st_size
    assert stats["score_seconds"]["4"] == 6
    assert len(service.filter_records(ids, {"game": "game a", "score": 0, "category": "idle"})) == 3
    assert not service.filter_records(ids, {"language": "en"})
    assert any("стримера" in w for w in stats["warnings"])
    relaxed = WarningThresholds(min_positive=0, min_negative=0, max_streamer_share=1)
    assert not service.statistics(ids, relaxed)["warnings"]
    single_group = service.read_snapshot(service.snapshot(collection, {}))
    assert single_group["splits"] == {"unassigned": ids}
    with pytest.raises(ValueError, match="group crosses"):
        service.snapshot(collection, {}, {"train": ids[:2], "test": ids[2:]})
    for index, identifier in enumerate(ids):
        library.update([identifier], {"streamer_id": f"streamer-{index}"})
    snapshot = service.snapshot(collection, AppConfig().model_dump(mode="json"))
    before = snapshot.read_bytes()
    payload = service.read_snapshot(snapshot)
    assert set(payload["splits"]) == {"train", "validation", "test"}
    assert len({i for values in payload["splits"].values() for i in values}) == 3
    library.update(ids, {"game": "Changed"})
    document = library.document(ids[0])
    document.annotations = []
    library.repository.save(library.annotation_path(ids[0]), document)
    assert snapshot.read_bytes() == before
    assert service.read_snapshot(snapshot)["videos"][0]["metadata"]["game"] == "Game A"
    altered = json.loads(before)
    altered["version_id"] = "tampered"
    snapshot.write_text(json.dumps(altered), "utf-8")
    with pytest.raises(ValueError, match="modified"):
        service.read_snapshot(snapshot)
    with pytest.raises(ValueError, match="exactly once"):
        service.snapshot(collection, {}, {"train": ids, "test": ids[:1]})
    sources[0].unlink()
    assert ids[0] in service.statistics(ids)["missing_files"]


def test_portable_bundle_relocation_and_negative_clip(tmp_path, media_tools, sources):
    library = VideoLibrary(tmp_path / "data", media_tools["ffprobe"])
    ids = populate(library, sources)
    service = DatasetService(library, tmp_path / "cache")
    bundle = service.export_dataset(ids, tmp_path / "bundle", True)
    bundle.rename(tmp_path / "relocated")
    new_library = VideoLibrary(tmp_path / "other-data", media_tools["ffprobe"])
    imported = new_library.import_bundle(tmp_path / "relocated")
    assert len(imported) == 3
    for record in imported:
        assert record.path.is_file()
        document = new_library.document(record.video_id)
        assert document.video_path == record.path
        assert len(document.annotations) == 3
        assert all(a.video_id == record.video_id for a in document.annotations)
        assert record.language == "ru"
    negative = library.document(ids[0]).annotations[0]
    clip = service.export_annotation_clip(
        ids[0], negative.id, tmp_path / "negative.mp4", media_tools["ffmpeg"]
    )
    data = json.loads(clip.with_suffix(".json").read_text("utf-8"))
    assert data["importance"] == 0 and data["clip_start"] == 0 and data["clip_end"] == 2
    assert data["source_start"] == 0 and data["game"] == "Game A"
    assert probe(clip, media_tools["ffprobe"]).duration == pytest.approx(2, abs=0.1)
    metadata_only = service.export_dataset(ids, tmp_path / "metadata", False)
    assert not list(metadata_only.rglob("*.mp4"))
    assert len(json.loads((metadata_only / "manifest.json").read_text())["videos"]) == 3
    with pytest.raises(FileExistsError):
        service.export_dataset(ids, metadata_only, False)


def test_library_gui_collection_annotation_relaunch_export(
    qt_app, tmp_path, media_tools, sources, monkeypatch
):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialog, QFileDialog, QInputDialog, QLineEdit, QMessageBox

    from video_highlight.gui.main_window import MainWindow, configure_style

    configure_style(qt_app)

    def wait(predicate):
        deadline = time.monotonic() + 10
        while not predicate() and time.monotonic() < deadline:
            QTest.qWait(20)
        assert predicate()

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    config = AppConfig.model_validate(
        {
            "runtime": media_tools,
            "storage": {"data_dir": str(tmp_path / "data"), "cache_dir": str(tmp_path / "cache")},
        }
    )
    window = MainWindow(config)
    window.show()
    page = window.library_page
    wait(lambda: page.future is None)
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: ([str(sources[0])], ""))
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a, **k: ("Ссылка на оригинал", True))
    page.add_files()
    wait(lambda: page.future is None and len(page.records) == 1)
    identifier = page.records[0].video_id
    page.table.selectRow(0)

    def edit_dialog(dialog):
        dialog.findChild(QLineEdit, "game").setText("GUI game")
        dialog.findChild(QLineEdit, "language").setText("ru")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", edit_dialog)
    page.edit_metadata()
    wait(lambda: page.future is None)
    page.table.selectRow(0)
    page.open_selected()
    editor = window.annotation_page
    wait(lambda: editor.service is not None and not editor.loading)
    editor.service.put(SegmentAnnotation(start=0, end=2, importance=0))
    editor.service.put(SegmentAnnotation(start=2, end=4, importance=4))
    editor.changed()
    editor.playback.seek(3)
    editor.playback.set_rate(2)
    editor.save_async()
    wait(lambda: editor.save_future is None)
    assert editor.document_path == page.library.annotation_path(identifier)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Coursework", True))
    page.create_collection()
    wait(lambda: page.future is None)
    collection = page.current_collection()
    page.collection.setCurrentIndex(0)
    wait(lambda: page.future is None)
    page.table.selectRow(0)
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a, **k: (a[3][0], True))
    page.add_to_collection()
    wait(lambda: page.future is None)
    page.collection.setCurrentIndex(page.collection.findData(collection.id))
    wait(lambda: page.future is None)
    assert page.current_stats["positive"] == page.current_stats["negative"] == 1
    window.tabs.setCurrentWidget(page)
    wait(lambda: page.future is None and editor.save_future is None)
    Path("artifacts").mkdir(exist_ok=True)
    window.grab().save("artifacts/library-workspace.png")
    window.close()
    wait(lambda: window.safe_close)
    reopened = MainWindow(config)
    reopened.show()
    page = reopened.library_page
    wait(lambda: page.future is None)
    page.table.selectRow(0)
    page.open_selected()
    editor = reopened.annotation_page
    wait(lambda: editor.service is not None and not editor.loading)
    assert len(editor.service.document.annotations) == 2
    assert editor.playback.requested_rate == 2
    assert editor.service.document.playback_state.position == pytest.approx(3, abs=0.2)
    assert page.library.get(identifier).game == "GUI game"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("gui-export", True))
    page.export_full()
    wait(lambda: page.future is None)
    assert (tmp_path / "gui-export" / "manifest.json").is_file()
    reopened.close()
    wait(lambda: reopened.safe_close)
