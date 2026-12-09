import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from video_highlight.core.config import AppConfig
from video_highlight.core.entities import SegmentAnnotation
from video_highlight.datasets.annotation_converter import AnnotationConverter
from video_highlight.datasets.annotation_document import AnnotationDocument
from video_highlight.datasets.custom import CustomDataset
from video_highlight.gui.main_window import MainWindow, configure_style
from video_highlight.gui.widgets.timeline import Timeline
from video_highlight.models.registry import default_registry
from video_highlight.training.trainer import Trainer
from video_highlight.video.metadata import probe
from video_highlight.video.waveform import extract_waveform


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(20)
    assert predicate(), "Workspace operation timed out"


def make_video(path, media_tools, color="red"):
    subprocess.run(
        [
            media_tools["ffmpeg"],
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=64x48:r=10:d=8",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=8000:duration=8",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
    )


def test_editor_autosave_shortcuts_undo_reopen_and_waveform(
    qt_app, tmp_path, media_tools, monkeypatch
):
    app = QApplication.instance() or QApplication([])
    from PySide6.QtCore import QStandardPaths
    from PySide6.QtGui import QFont, QFontDatabase

    for location in QStandardPaths.standardLocations(QStandardPaths.StandardLocation.FontsLocation):
        font = Path(location) / "segoeui.ttf"
        if font.exists():
            QFontDatabase.addApplicationFont(str(font))
    app.setFont(QFont("Segoe UI", 9))
    configure_style(app)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes
    )
    config = AppConfig.model_validate(
        {
            "runtime": media_tools,
            "storage": {"data_dir": str(tmp_path / "data"), "cache_dir": str(tmp_path / "cache")},
        }
    )
    video = tmp_path / "video.mp4"
    make_video(video, media_tools)
    window = MainWindow(config)
    window.show()
    page = window.annotation_page
    page.open_video(video)
    wait_for(lambda: page.service is not None and not page.playback.restore_pending)
    wait_for(lambda: page.timeline.waveform is not None)
    assert len(page.timeline.waveform["min"]) > 0
    assert max(page.timeline.waveform["max"]) > 0.05
    page.playback.seek(1)
    page.timeline.setFocus()
    QTest.keyClick(page.timeline, Qt.Key.Key_I)
    page.playback.seek(3)
    QTest.keyClick(page.timeline, Qt.Key.Key_O)
    QTest.keyClick(page.timeline, Qt.Key.Key_4)
    page.editor.categories.item(0).setCheckState(Qt.CheckState.Checked)
    page.editor.categories.item(3).setCheckState(Qt.CheckState.Checked)
    QTest.keyClick(page.timeline, Qt.Key.Key_Return)
    assert len(page.service.document.annotations) == 1
    annotation = page.service.document.annotations[0]
    assert (annotation.start, annotation.end, annotation.importance) == (1, 3, 4)
    assert len(annotation.categories) == 2
    wait_for(lambda: page.saved_revision == page.service.revision)
    saved = json.loads(page.document_path.read_text("utf-8"))
    assert saved["annotations"][0]["importance"] == 4
    page.select_annotation(annotation.id)
    page.editor.description.setFocus()
    QTest.keyClicks(page.editor.description, "I O K 01234")
    assert page.editor.description.toPlainText() == "I O K 01234"
    assert page.editor.start.value() == 1 and page.editor.score == 4
    wait_for(lambda: page.service.document.annotations[0].description == "I O K 01234")
    page.history(False)
    assert page.service.document.annotations[0].description == ""
    page.history(True)
    assert page.service.document.annotations[0].description == "I O K 01234"
    page.select_annotation(annotation.id)
    page.editor.context_end.setText("2")  # invalid: end of context precedes event end
    QTest.qWait(700)
    assert not page.flush_editor()
    assert page.service.document.annotations[0].context_end is None
    page.escape()
    page.playback.seek(5)
    page.playback.set_rate(2)
    path = page.document_path
    Path("artifacts").mkdir(exist_ok=True)
    window.grab().save("artifacts/annotation-workspace.png")
    window.close()
    wait_for(lambda: window.safe_close)
    assert json.loads(path.read_text("utf-8"))["playback_state"] == {"position": 5, "speed": 2}
    reopened = MainWindow(config)
    reopened.show()
    reopened.annotation_page.open_video(video)
    wait_for(
        lambda: reopened.annotation_page.service is not None
        and not reopened.annotation_page.playback.restore_pending
    )
    assert reopened.annotation_page.playback.position == 5
    assert reopened.annotation_page.playback.player.playbackRate() == 2
    assert len(reopened.annotation_page.service.document.annotations) == 1
    restored = reopened.annotation_page
    prediction = SegmentAnnotation(
        start=4, end=6, importance=3.2, source="test-model", status="proposed"
    )
    restored.service.commit(predictions=[prediction])
    restored.refresh()
    restored.select_prediction(0)
    restored.editor.set_score(3)
    assert restored.confirm_prediction()
    assert len(restored.service.document.annotations) == 2
    assert restored.service.document.annotations[-1].source == "test-model"
    assert restored.service.document.annotations[-1].status == "confirmed"
    reopened.close()
    wait_for(lambda: reopened.safe_close)
    app.processEvents()


def test_timeline_drag_resize_selection_and_large_view(qt_app):
    app = QApplication.instance() or QApplication([])
    timeline = Timeline()
    timeline.resize(1000, 200)
    timeline.set_duration(100)
    value = SegmentAnnotation(start=10, end=20, importance=3)
    timeline.set_annotations([value])
    timeline.show()
    app.processEvents()
    edits, selections = [], []
    timeline.annotation_moved.connect(lambda *args: edits.append(args))
    timeline.selection_changed.connect(lambda *args: selections.append(args))
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, pos=QPoint(150, 60))
    QTest.mouseMove(timeline, QPoint(250, 60), 10)
    assert not edits
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, pos=QPoint(250, 60))
    assert len(edits) == 1 and edits[0][1:] == (20, 30)
    assert (value.start, value.end) == (10, 20)  # preview never mutates stored values
    app.processEvents()
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, pos=QPoint(199, 60))
    QTest.mouseMove(timeline, QPoint(250, 60), 10)
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, pos=QPoint(250, 60))
    assert edits[-1][1:] == (10, 25)
    QTest.mousePress(timeline, Qt.MouseButton.LeftButton, pos=QPoint(400, 60))
    QTest.mouseMove(timeline, QPoint(500, 60), 10)
    QTest.mouseRelease(timeline, Qt.MouseButton.LeftButton, pos=QPoint(500, 60))
    assert selections[-1] == (40, 50)
    timeline.zoom(10, anchor=45)
    assert timeline.span == 10
    assert selections[-1] == (40, 50)
    timeline.set_duration(10800)
    items = [SegmentAnnotation(start=i, end=i + 0.9, importance=i % 5) for i in range(10000)]
    started = time.monotonic()
    timeline.set_annotations(items)
    timeline.set_view(9000, 20)
    timeline.repaint()
    assert time.monotonic() - started < 2
    assert len(timeline.rects) <= 22
    timeline.close()


def test_v2_export_bundle_trains_existing_model(tmp_path, media_tools):
    config = AppConfig.model_validate(
        {
            "runtime": media_tools,
            "model": {"pretrained": False, "hidden_size": 8, "num_layers": 1},
            "video": {"frames_per_segment": 2, "image_size": 32},
            "training": {"epochs": 1, "batch_size": 2},
        }
    )
    documents = []
    for i, color in enumerate(("red", "blue", "green")):
        video = tmp_path / f"{color}.mp4"
        make_video(video, media_tools, color)
        documents.append(
            AnnotationDocument(
                video_id=str(i),
                video_path=video,
                duration=8,
                annotations=[
                    SegmentAnnotation(start=0, end=4, importance=4, categories=["gameplay"]),
                    SegmentAnnotation(start=4, end=8, importance=0),
                ],
            )
        )
    result = AnnotationConverter().export_bundle(documents, tmp_path / "manifest.json", config)
    assert result["videos"] == 3 and result["positive"] == result["negative"] == 6
    prepared = json.loads(Path(result["prepared_path"]).read_text("utf-8"))
    train, val = (
        CustomDataset(prepared, "train", config),
        CustomDataset(prepared, "validation", config),
    )
    model = default_registry().create(config.model.name, config.model)
    history = Trainer(model, config).fit(train, val, tmp_path / "checkpoints")
    assert len(history) == 1 and (tmp_path / "checkpoints/best.pt").exists()
    metadata = probe(documents[0].video_path, media_tools["ffprobe"])
    waveform = extract_waveform(metadata, tmp_path / "wave-cache", media_tools["ffmpeg"])
    cached = extract_waveform(metadata, tmp_path / "wave-cache", "not-an-executable")
    assert list(waveform["min"]) == list(cached["min"])
