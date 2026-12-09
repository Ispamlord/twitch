"""Integrated annotation workspace with asynchronous I/O and recoverable autosaves."""

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from uuid import uuid4

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QScrollBar,
    QSlider,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from video_highlight.core.entities import SegmentAnnotation
from video_highlight.core.interfaces import CancelledError
from video_highlight.datasets.annotation_converter import AnnotationConverter
from video_highlight.datasets.annotation_document import AnnotationDocument, PlaybackState
from video_highlight.datasets.annotation_repository import AnnotationRepository
from video_highlight.gui.widgets.annotation_editor import AnnotationEditor
from video_highlight.gui.widgets.annotation_list import AnnotationList
from video_highlight.gui.widgets.playback_controls import PlaybackControls
from video_highlight.gui.widgets.timeline import Timeline
from video_highlight.services.annotation_service import AnnotationService
from video_highlight.storage.json_store import save_json
from video_highlight.video.metadata import probe
from video_highlight.video.playback_controller import PlaybackController
from video_highlight.video.waveform import extract_waveform

SHORTCUTS = {
    "play": "Space",
    "back": "Left",
    "forward": "Right",
    "back30": "Shift+Left",
    "forward30": "Shift+Right",
    "back1": "Ctrl+Left",
    "forward1": "Ctrl+Right",
    "home": "Home",
    "end": "End",
    "in": "I",
    "out": "O",
    "climax": "K",
    "score0": "0",
    "score1": "1",
    "score2": "2",
    "score3": "3",
    "score4": "4",
    "rate0.5": "F5",
    "rate1": "F6",
    "rate2": "F7",
    "rate4": "F8",
    "save_interval": "Return",
    "clear": "Escape",
    "loop": "L",
    "delete": "Delete",
    "undo": "Ctrl+Z",
    "redo": "Ctrl+Y",
    "save": "Ctrl+S",
    "open": "Ctrl+O",
}


class AnnotationPage(QWidget):
    """UI orchestration only; domain edits, conversion and persistence are separate."""

    video_opened = Signal(object)
    ready_to_close = Signal()

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self.service = None
        self.metadata = None
        self.document_path = None
        self.repository = AnnotationRepository()
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="annotation-io")
        self.save_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="annotation-save")
        self.jobs = []
        self.save_future = None
        self.save_again = False
        self.closing = False
        self.pending_open = None
        self.wave_cancel = Event()
        self.saved_revision = -1
        self.selected_prediction = None
        self.loading = False
        self.editor_dirty = False
        self.shortcuts = dict(SHORTCUTS)
        self.settings_path = config.storage.data_dir / "annotation-settings.json"
        if self.settings_path.exists():
            try:
                settings = json.loads(self.settings_path.read_text("utf-8"))
                self.shortcuts.update(settings.get("shortcuts", {}))
            except (OSError, ValueError):
                logging.getLogger(__name__).exception("Cannot load annotation settings")
        self.playback = PlaybackController(self)
        self.playback.error.connect(self.notify_error)
        self.build_ui()
        self.timer = QTimer(self)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self.poll_jobs)
        self.timer.start()
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(350)
        self.save_timer.timeout.connect(self.save_async)
        self.edit_timer = QTimer(self)
        self.edit_timer.setSingleShot(True)
        self.edit_timer.setInterval(600)
        self.edit_timer.timeout.connect(self.autocommit)
        self.position_timer = QTimer(self)
        self.position_timer.setInterval(5000)
        self.position_timer.timeout.connect(self.save_async)
        self.position_timer.start()
        QApplication.instance().installEventFilter(self)

    def button(self, row, text, action, checkable=False):
        button = QPushButton(text)
        button.setCheckable(checkable)
        button.clicked.connect(action)
        row.addWidget(button)
        return button

    def build_ui(self):
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        self.button(toolbar, "Открыть видео", self.choose_video)
        self.button(toolbar, "Импорт JSON", self.import_document)
        self.button(toolbar, "Экспорт JSON", self.export_document)
        self.button(toolbar, "Для обучения", self.export_training)
        self.button(toolbar, "Клавиши", self.configure_shortcut)
        self.button(toolbar, "Категории", self.configure_category)
        self.button(toolbar, "Статистика", self.show_statistics)
        layout.addLayout(toolbar)
        self.filename = QLabel("Откройте видео для разметки")
        self.filename.setWordWrap(True)
        layout.addWidget(self.filename)
        self.vertical_split = QSplitter(Qt.Orientation.Vertical)
        self.top_split = QSplitter(Qt.Orientation.Horizontal)
        video_panel = QWidget()
        video_layout = QVBoxLayout(video_panel)
        self.video_widget = QVideoWidget()
        self.video_widget.setMinimumHeight(180)
        self.video_widget.setAspectRatioMode(Qt.AspectRatioMode.KeepAspectRatio)
        self.playback.player.setVideoOutput(self.video_widget)
        video_layout.addWidget(self.video_widget, 1)
        self.controls = PlaybackControls(self.playback, self.fullscreen)
        video_layout.addWidget(self.controls)
        self.top_split.addWidget(video_panel)
        self.editor = AnnotationEditor()
        self.editor.setMinimumWidth(270)
        editor_scroll = QScrollArea()
        editor_scroll.setWidgetResizable(True)
        editor_scroll.setWidget(self.editor)
        self.editor_scroll = editor_scroll
        self.top_split.addWidget(editor_scroll)
        self.top_split.setSizes([800, 310])
        self.vertical_split.addWidget(self.top_split)
        timeline_panel = QWidget()
        timeline_layout = QVBoxLayout(timeline_panel)
        row = QHBoxLayout()
        self.button(row, "I · начало", self.mark_in)
        self.button(row, "O · конец", self.mark_out)
        self.button(row, "K · пик", self.mark_climax)
        self.button(row, "Новый", self.clear_selection)
        self.button(row, "◀ фрагмент", lambda: self.navigate(-1))
        self.button(row, "фрагмент ▶", lambda: self.navigate(1))
        self.button(row, "▶ выделение", lambda: self.play_selection(False))
        self.loop_button = self.button(row, "Цикл · L", self.toggle_loop, True)
        self.button(row, "К началу", lambda: self.playback.seek(self.editor.start.value()))
        self.button(row, "К концу", lambda: self.playback.seek(self.editor.end.value()))
        timeline_layout.addLayout(row)
        row = QHBoxLayout()
        self.quick = QCheckBox("Быстрая разметка")
        self.quick.setChecked(True)
        row.addWidget(self.quick)
        self.resume = QCheckBox("Продолжать после сохранения")
        row.addWidget(self.resume)
        row.addWidget(QLabel("До/после, с"))
        self.radius = QDoubleSpinBox()
        self.radius.setRange(0.1, 3600)
        self.radius.setValue(10)
        row.addWidget(self.radius)
        for radius in (5, 10, 15, 30):
            self.button(row, f"±{radius}", lambda checked=False, r=radius: self.around(r))
        self.button(row, "± своё", lambda: self.around(self.radius.value()))
        self.button(row, "Просмотрено", self.mark_reviewed)
        self.button(row, "Заполнить пробелы", self.fill_gaps)
        timeline_layout.addLayout(row)
        row = QHBoxLayout()
        self.button(row, "−", lambda: self.timeline.zoom(1 / 2))
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(0, 100)
        self.zoom_slider.setMaximumWidth(140)
        self.zoom_slider.valueChanged.connect(self.zoom_from_slider)
        row.addWidget(self.zoom_slider)
        self.button(row, "+", lambda: self.timeline.zoom(2))
        self.button(row, "Всё видео", lambda: self.timeline.set_view(0, self.timeline.duration))
        self.button(row, "Выделение крупно", self.zoom_selection)
        self.button(
            row,
            "Редактор",
            lambda: self.editor_scroll.setVisible(not self.editor_scroll.isVisible()),
        )
        self.button(
            row, "Список", lambda: self.table_panel.setVisible(not self.table_panel.isVisible())
        )
        self.button(row, "Undo", lambda: self.history(False))
        self.button(row, "Redo", lambda: self.history(True))
        timeline_layout.addLayout(row)
        self.timeline = Timeline()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.timeline)
        scroll.setMinimumHeight(145)
        timeline_layout.addWidget(scroll)
        self.pan = QScrollBar(Qt.Orientation.Horizontal)
        self.pan.setRange(0, 1000000)
        self.pan.valueChanged.connect(
            lambda value: self.timeline.set_view(
                value / 1000000 * max(0, self.timeline.duration - self.timeline.span),
                self.timeline.span,
            )
        )
        timeline_layout.addWidget(self.pan)
        self.overview = Timeline()
        self.overview.setMinimumHeight(45)
        self.overview.setMaximumHeight(45)
        self.overview.seek_requested.connect(self.playback.scrub)
        timeline_layout.addWidget(self.overview)
        self.vertical_split.addWidget(timeline_panel)
        self.table_panel = QWidget()
        table_layout = QVBoxLayout(self.table_panel)
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Поиск описания")
        filters.addWidget(self.search)
        self.score_filter = QComboBox()
        self.score_filter.addItems(["Все оценки", "0", "1", "2", "3", "4"])
        filters.addWidget(self.score_filter)
        self.category_filter = QComboBox()
        self.category_filter.addItem("Все категории", "")
        filters.addWidget(self.category_filter)
        self.annotator_filter = QLineEdit()
        self.annotator_filter.setPlaceholderText("Разметчик")
        filters.addWidget(self.annotator_filter)
        self.source_filter = QLineEdit()
        self.source_filter.setPlaceholderText("Источник")
        filters.addWidget(self.source_filter)
        self.status_filter = QComboBox()
        self.status_filter.addItems(["Все статусы", "confirmed", "proposed", "rejected"])
        filters.addWidget(self.status_filter)
        table_layout.addLayout(filters)
        self.table = AnnotationList()
        table_layout.addWidget(self.table)
        row = QHBoxLayout()
        self.button(row, "Копировать", self.copy_annotation)
        self.button(row, "Удалить", self.delete_annotation)
        self.button(row, "Экспорт MP4", self.export_clip)
        self.button(row, "Предсказания JSON", self.import_predictions)
        self.prediction_combo = QComboBox()
        row.addWidget(self.prediction_combo)
        self.prediction_combo.activated.connect(self.select_prediction)
        self.button(row, "Подтвердить", self.confirm_prediction)
        self.button(row, "Отклонить", self.reject_prediction)
        table_layout.addLayout(row)
        self.vertical_split.addWidget(self.table_panel)
        self.vertical_split.setSizes([400, 260, 150])
        layout.addWidget(self.vertical_split, 1)
        self.status = QLabel("Разметка не загружена")
        self.status.setWordWrap(True)
        self.status.setMaximumHeight(48)
        layout.addWidget(self.status)
        self.editor.save_requested.connect(self.save_interval)
        self.editor.changed.connect(self.editor_changed)
        self.timeline.seek_requested.connect(self.playback.scrub)
        self.timeline.selection_changed.connect(self.selection_from_timeline)
        self.timeline.selection_started.connect(self.clear_selection)
        self.timeline.annotation_selected.connect(self.select_annotation)
        self.timeline.annotation_moved.connect(self.move_annotation)
        self.timeline.context_action.connect(self.context_action)
        self.timeline.view_changed.connect(self.view_changed)
        self.table.selected.connect(self.select_annotation)
        self.table.activated_annotation.connect(self.goto_annotation)
        self.playback.position_changed.connect(self.timeline.set_position)
        self.playback.position_changed.connect(self.overview.set_position)
        for field in (self.search, self.annotator_filter, self.source_filter):
            field.textChanged.connect(self.refresh)
        for field in (self.score_filter, self.category_filter, self.status_filter):
            field.currentIndexChanged.connect(self.refresh)

    def notify_error(self, text):
        self.status.setText("Ошибка: " + str(text))
        self.status.setStyleSheet("color:#ff8492")

    def submit(self, function, callback):
        self.jobs.append((self.executor.submit(function), callback))

    def poll_jobs(self):
        for future, callback in list(self.jobs):
            if future.done():
                self.jobs.remove((future, callback))
                try:
                    callback(future.result())
                except CancelledError:
                    logging.getLogger(__name__).info("Annotation background job cancelled")
                except Exception as error:
                    logging.getLogger(__name__).exception("Annotation operation failed")
                    self.notify_error(str(error))
                    self.closing = False
                    self.loading = False
                    self.setEnabled(True)
        if self.save_future and self.save_future.done():
            future, self.save_future = self.save_future, None
            try:
                future.result()
                self.saved_revision = self.saving_revision
                self.status.setStyleSheet("")
                self.status.setText(f"Сохранено: {self.document_path}")
            except Exception as error:
                logging.getLogger(__name__).exception("Autosave failed")
                self.notify_error(f"Разметка НЕ сохранена: {error}. Ctrl+S — повторить.")
                self.closing = False
                self.setEnabled(True)
                self.position_timer.start()
                self.pending_open = None
                self.save_again = False
            if self.save_again:
                self.save_again = False
                self.save_async()
        if self.pending_open and not self.save_future and not self.save_again:
            action, self.pending_open = self.pending_open, None
            action()
        if self.closing and not self.jobs and not self.save_future:
            self.playback.close()
            self.executor.shutdown(wait=False)
            self.save_executor.shutdown(wait=False)
            self.timer.stop()
            QApplication.instance().removeEventFilter(self)
            self.ready_to_close.emit()

    def choose_video(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Открыть видео", filter="Video (*.mp4 *.mkv *.mov *.avi *.webm)"
        )
        if filename:
            self.open_video(Path(filename))

    def open_video(self, path: Path):
        def begin():
            if self.loading:
                return
            self.loading = True
            self.setEnabled(False)
            self.wave_cancel.set()
            self.status.setText("Чтение метаданных и разметки…")

            def load():
                metadata = probe(path, self.config.runtime.ffprobe)
                destination = (
                    self.config.storage.data_dir / "annotations" / f"{metadata.video_id}.json"
                )
                from video_highlight.storage.library import VideoLibrary

                library = VideoLibrary(self.config.storage.data_dir, self.config.runtime.ffprobe)
                if (library.folder(metadata.video_id) / "metadata.json").exists():
                    destination = library.annotation_path(metadata.video_id)
                document = (
                    self.repository.load(destination)
                    if destination.exists()
                    else AnnotationDocument(
                        video_id=metadata.video_id,
                        video_path=metadata.path,
                        duration=metadata.duration,
                    )
                )
                # Same contents moved to another path: preserve labels, update location.
                document.video_path = metadata.path
                return metadata, document, destination

            self.submit(load, self.loaded)

        self.switch_after_save(begin)

    def switch_after_save(self, action):
        if self.service:
            if not self.resolve_draft():
                return
            self.pending_open = action
            self.save_async()
        else:
            action()

    def loaded(self, result):
        self.loading = False
        self.setEnabled(True)
        self.metadata, document, self.document_path = result
        self.service = AnnotationService(document)
        self.saved_revision = -1
        self.filename.setText(f"{document.video_path.name} · {document.duration:.3f} с")
        position = document.playback_state.position
        if (
            position > 0
            and QMessageBox.question(
                self, "Продолжить просмотр?", f"Продолжить с {position:.3f} с?"
            )
            != QMessageBox.StandardButton.Yes
        ):
            position = 0
        self.playback.open(document.video_path, position, document.playback_state.speed)
        self.timeline.set_duration(document.duration)
        self.overview.set_duration(document.duration)
        self.timeline.waveform = None
        self.update_categories()
        self.editor.load(None, 0, min(2, document.duration))
        self.editor_dirty = False
        workspace = document.workspace
        if "view" in workspace:
            self.timeline.set_view(*workspace["view"])
        if "top_sizes" in workspace:
            self.top_split.setSizes(workspace["top_sizes"])
        if "vertical_sizes" in workspace:
            self.vertical_split.setSizes(workspace["vertical_sizes"])
        self.radius.setValue(workspace.get("radius", 10))
        self.quick.setChecked(workspace.get("quick", True))
        self.resume.setChecked(workspace.get("resume", False))
        self.editor_scroll.setVisible(workspace.get("editor_visible", True))
        self.table_panel.setVisible(workspace.get("list_visible", True))
        self.refresh()
        self.video_opened.emit(document.video_path)
        self.wave_cancel = Event()
        token = self.wave_cancel
        metadata = self.metadata

        def waveform_ready(waveform):
            if self.metadata is metadata and not token.is_set():
                self.timeline.waveform = waveform
                self.timeline.update()

        self.submit(
            lambda: extract_waveform(
                metadata,
                self.config.storage.cache_dir / "waveforms",
                self.config.runtime.ffmpeg,
                token,
            ),
            waveform_ready,
        )
        self.save_async()

    def update_categories(self):
        unknown = {
            category: category
            for annotation in self.service.document.annotations
            for category in annotation.categories
            if category not in self.service.document.categories
        }
        if unknown:
            self.service.document.categories = self.service.document.categories | unknown
        self.editor.set_categories(self.service.document.categories)
        self.table.table_model.category_titles = self.service.document.categories
        self.category_filter.blockSignals(True)
        self.category_filter.clear()
        self.category_filter.addItem("Все категории", "")
        for key, title in self.service.document.categories.items():
            self.category_filter.addItem(title, key)
        self.category_filter.blockSignals(False)

    def save_async(self):
        if not self.service or self.loading:
            return
        if self.save_future:
            self.save_again = True
            return
        self.save_timer.stop()
        document = self.service.document
        document.playback_state = PlaybackState(
            position=min(
                document.duration,
                self.playback.pending_position
                if self.playback.restore_pending
                else self.playback.position,
            ),
            speed=self.playback.requested_rate,
        )
        document.workspace = {
            "view": [self.timeline.origin, self.timeline.span],
            "top_sizes": self.top_split.sizes(),
            "vertical_sizes": self.vertical_split.sizes(),
            "radius": self.radius.value(),
            "quick": self.quick.isChecked(),
            "resume": self.resume.isChecked(),
            "editor_visible": self.editor_scroll.isVisible(),
            "list_visible": self.table_panel.isVisible(),
        }
        # AnnotationService replaces lists and records; a shallow snapshot is stable,
        # while JSON serialization and disk I/O run entirely in the save executor.
        snapshot = document.model_copy(deep=False)
        self.saving_revision = self.service.revision
        self.save_future = self.save_executor.submit(
            self.repository.save, self.document_path, snapshot
        )
        self.status.setText("Сохранение…")

    def changed(self):
        self.refresh()
        self.status.setText("Есть изменения · автосохранение…")
        self.save_timer.start()

    def refresh(self, *_):
        if not self.service:
            return
        items = self.service.document.annotations
        score = self.score_filter.currentText()
        category = self.category_filter.currentData()
        status = self.status_filter.currentText()
        visible = [
            a
            for a in items
            if (score == "Все оценки" or a.importance == int(score))
            and (not category or category in a.categories)
            and (status == "Все статусы" or a.status == status)
            and self.search.text().casefold() in a.description.casefold()
            and self.annotator_filter.text().casefold() in a.annotator_id.casefold()
            and self.source_filter.text().casefold() in a.source.casefold()
        ]
        self.timeline.set_annotations(visible)
        self.timeline.reviewed = self.service.document.reviewed_ranges
        self.timeline.predictions = [
            a for a in self.service.document.predictions if a.status != "rejected"
        ]
        self.overview.reviewed = self.service.document.reviewed_ranges
        self.overview.update()
        self.table.set_items(visible)
        self.table.select_id(self.editor.identifier)
        self.prediction_combo.blockSignals(True)
        self.prediction_combo.clear()
        for prediction in self.service.document.predictions:
            if prediction.status == "proposed":
                self.prediction_combo.addItem(
                    f"{prediction.start:.1f}–{prediction.end:.1f}", prediction.id
                )
        self.prediction_combo.blockSignals(False)

    def editor_changed(self):
        self.editor_dirty = True
        self.timeline.selection = self.editor.start.value(), self.editor.end.value()
        self.timeline.update()
        if self.editor.identifier and self.selected_prediction is None:
            self.edit_timer.start()

    def autocommit(self):
        if self.service and self.editor.identifier and self.selected_prediction is None:
            self.save_interval(explicit=False)

    def flush_editor(self):
        if self.editor_dirty and self.editor.identifier and not self.selected_prediction:
            self.edit_timer.stop()
            return self.save_interval(explicit=False)
        return True

    def save_interval(self, checked=False, explicit=True):
        if not self.service:
            return False
        try:
            annotation = self.editor.value()
            if self.selected_prediction:
                if not explicit:
                    return False
                return self.confirm_prediction()
            self.service.put(annotation)
            self.edit_timer.stop()
            self.editor_dirty = False
            if explicit and self.quick.isChecked():
                self.clear_selection()
            else:
                self.editor.original = annotation
                self.editor.identifier = annotation.id
                self.timeline.selected_id = annotation.id
            self.changed()
            if explicit and self.resume.isChecked():
                self.playback.player.play()
            return True
        except ValueError as error:
            self.notify_error(str(error))
            return False

    def clear_selection(self, checked=False, discard=False):
        if not discard and not self.flush_editor():
            return
        self.edit_timer.stop()
        self.selected_prediction = None
        self.editor.load(
            None, self.playback.position, min(self.timeline.duration, self.playback.position + 2)
        )
        self.editor_dirty = False
        self.timeline.selection = None
        self.timeline.selected_id = None
        self.timeline.update()
        self.table.clearSelection()

    def selection_from_timeline(self, start, end):
        if not self.flush_editor():
            return
        self.selected_prediction = None
        self.editor.loading = True
        self.editor.start.setValue(start)
        self.editor.end.setValue(end)
        self.editor.loading = False
        self.editor_dirty = True

    def select_annotation(self, identifier):
        if not self.service or not self.flush_editor():
            return
        annotation = next(
            (a for a in self.service.document.annotations if a.id == identifier), None
        )
        if annotation:
            self.selected_prediction = None
            self.editor.load(annotation)
            self.editor_dirty = False
            self.timeline.selected_id = identifier
            self.timeline.selection = annotation.start, annotation.end
            self.timeline.update()
            self.table.select_id(identifier)

    def goto_annotation(self, identifier):
        self.select_annotation(identifier)
        self.playback.seek(self.editor.start.value())

    def move_annotation(self, identifier, start, end):
        try:
            annotation = next(a for a in self.service.document.annotations if a.id == identifier)
            delta = start - annotation.start
            values = annotation.model_dump() | {"start": start, "end": end}
            if abs((end - start) - annotation.duration) < 1e-6:
                for key in ("climax_time", "context_start", "context_end"):
                    if values[key] is not None:
                        values[key] += delta
            self.service.put(SegmentAnnotation.model_validate(values))
            self.select_annotation(identifier)
            self.changed()
        except ValueError as error:
            self.notify_error(str(error))

    def mark_in(self):
        self.editor.start.setValue(self.playback.position)

    def mark_out(self):
        self.editor.end.setValue(self.playback.position)

    def mark_climax(self):
        self.editor.climax.setText(f"{self.playback.position:.3f}")

    def around(self, radius):
        self.flush_editor()
        self.clear_selection()
        self.editor.start.setValue(max(0, self.playback.position - radius))
        self.editor.end.setValue(min(self.timeline.duration, self.playback.position + radius))

    def play_selection(self, loop):
        try:
            self.playback.play_selection(self.editor.start.value(), self.editor.end.value(), loop)
        except ValueError as error:
            self.notify_error(str(error))

    def toggle_loop(self):
        self.playback.loop = self.loop_button.isChecked()
        if self.playback.loop:
            self.play_selection(True)

    def history(self, redo):
        if self.service:
            self.flush_editor()
            self.service.redo() if redo else self.service.undo()
            self.clear_selection()
            self.update_categories()
            self.changed()

    def delete_annotation(self):
        if self.service and self.editor.identifier and not self.selected_prediction:
            self.edit_timer.stop()
            self.service.delete(self.editor.identifier)
            self.clear_selection(discard=True)
            self.changed()

    def copy_annotation(self):
        if (
            self.service
            and self.editor.identifier
            and not self.selected_prediction
            and self.flush_editor()
        ):
            annotation = self.service.copy(self.editor.identifier)
            self.changed()
            self.select_annotation(annotation.id)

    def navigate(self, direction):
        if not self.service:
            return
        items = sorted(self.service.document.annotations, key=lambda a: a.start)
        candidates = [a for a in items if (a.start - self.playback.position) * direction > 0.001]
        if candidates:
            self.goto_annotation(candidates[0 if direction > 0 else -1].id)

    def context_action(self, action, identifier):
        if action.startswith("score:"):
            self.editor.set_score(int(action.split(":")[1]))
        else:
            {
                "save": self.save_interval,
                "delete": self.delete_annotation,
                "copy": self.copy_annotation,
            }[action]()

    def view_changed(self, origin, span):
        self.pan.blockSignals(True)
        self.pan.setValue(round(origin / max(0.001, self.timeline.duration - span) * 1000000))
        self.pan.setPageStep(max(1, round(span / self.timeline.duration * 1000000)))
        self.pan.blockSignals(False)
        import math

        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(
            round(
                math.log(max(1, self.timeline.duration / span))
                / math.log(max(1.001, self.timeline.duration / 0.1))
                * 100
            )
        )
        self.zoom_slider.blockSignals(False)

    def zoom_from_slider(self, value):
        span = self.timeline.duration / (max(1, self.timeline.duration / 0.1) ** (value / 100))
        self.timeline.set_view(self.playback.position - span / 2, span)

    def zoom_selection(self):
        start, end = self.editor.start.value(), self.editor.end.value()
        if end > start:
            self.timeline.set_view(max(0, start - (end - start) * 0.1), (end - start) * 1.2)

    def fullscreen(self):
        self.video_widget.setFullScreen(not self.video_widget.isFullScreen())

    def mark_reviewed(self):
        if self.service:
            try:
                self.service.mark_reviewed(self.editor.start.value(), self.editor.end.value())
                self.changed()
            except ValueError as error:
                self.notify_error(str(error))

    def fill_gaps(self):
        if not self.service:
            return
        try:
            start, end = self.editor.start.value(), self.editor.end.value()
            gaps = self.service.fill_preview(start, end)
            score, ok = QInputDialog.getItem(
                self, "Заполнение", "Оценка для пробелов", ["0", "1"], 0, False
            )
            if (
                ok
                and QMessageBox.question(
                    self,
                    "Подтверждение заполнения",
                    f"Добавить {len(gaps)} интервалов "
                    f"общей длительностью {sum(b - a for a, b in gaps):.3f} с?\n"
                    "Существующая разметка останется без изменений.",
                )
                == QMessageBox.StandardButton.Yes
            ):
                self.service.fill(start, end, int(score))
                self.changed()
        except ValueError as error:
            self.notify_error(str(error))

    def show_statistics(self):
        if self.service:
            stats = self.service.statistics()
            rows = AnnotationConverter().convert(self.service.document)
            stats.update(
                segments_2s=len(rows),
                labelled=sum(r["label_mask"] for r in rows),
                positive=sum(r["binary_label"] == 1 for r in rows),
                negative=sum(r["binary_label"] == 0 for r in rows),
            )
            QMessageBox.information(
                self, "Статистика текущего видео", json.dumps(stats, ensure_ascii=False, indent=2)
            )

    def configure_category(self):
        if not self.service:
            return
        keys = list(self.service.document.categories)
        choices = ["+ Новая категория"] + [self.service.document.categories[k] for k in keys]
        choice, ok = QInputDialog.getItem(
            self, "Категории", "Добавить или переименовать", choices, 0, False
        )
        if not ok:
            return
        title, ok = QInputDialog.getText(
            self, "Категория", "Отображаемое название", text="" if choice == choices[0] else choice
        )
        if ok and title.strip():
            identifier = (
                "custom_" + uuid4().hex if choice == choices[0] else keys[choices.index(choice) - 1]
            )
            self.service.commit(
                categories=self.service.document.categories | {identifier: title.strip()}
            )
            self.update_categories()
            self.changed()

    def configure_shortcut(self):
        action, ok = QInputDialog.getItem(
            self, "Горячие клавиши", "Действие", list(self.shortcuts), 0, False
        )
        if not ok:
            return
        value, ok = QInputDialog.getText(
            self, "Клавиша", "Например: Ctrl+Shift+I", text=self.shortcuts[action]
        )
        sequence = QKeySequence(value).toString(QKeySequence.SequenceFormat.PortableText)
        if ok:
            if not sequence or any(
                QKeySequence(v) == QKeySequence(sequence)
                for k, v in self.shortcuts.items()
                if k != action
            ):
                self.notify_error("Пустое или уже используемое сочетание")
                return
            self.shortcuts[action] = sequence
            snapshot = dict(self.shortcuts)
            self.submit(
                lambda: save_json(self.settings_path, {"shortcuts": snapshot}),
                lambda _: self.status.setText("Горячие клавиши сохранены"),
            )

    def import_document(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Импорт разметки", filter="Разметка (*.json *.bak)"
        )
        if not filename:
            return
        path = Path(filename)

        def begin():
            if self.loading:
                return
            self.loading = True
            self.setEnabled(False)

            def load():
                raw = json.loads(path.read_text("utf-8-sig"))
                record = raw if "records" not in raw else raw["records"][0]
                if "records" in raw and len(raw["records"]) != 1:
                    raise ValueError("Импортируйте документ одной видеозаписи")
                source = Path(record["video_path"])
                source = source if source.is_absolute() else path.parent / source
                metadata = probe(source, self.config.runtime.ffprobe)
                document = self.repository.load(path, duration=metadata.duration)
                if document.video_id != metadata.video_id:
                    # Legacy external IDs may be arbitrary; v2 IDs identify source contents.
                    if raw.get("schema_version") == 2:
                        raise ValueError("Разметка относится к другому содержимому видео")
                    document.video_id = metadata.video_id
                if abs(document.duration - metadata.duration) > 0.1:
                    raise ValueError("Длительность разметки не соответствует видео")
                # Import into the content-addressed library; source JSON remains untouched.
                destination = (
                    self.config.storage.data_dir / "annotations" / f"{metadata.video_id}.json"
                )
                from video_highlight.storage.library import VideoLibrary

                library = VideoLibrary(self.config.storage.data_dir)
                if (library.folder(metadata.video_id) / "metadata.json").exists():
                    destination = library.annotation_path(metadata.video_id)
                return metadata, document, destination

            self.submit(load, self.loaded)

        self.switch_after_save(begin)

    def export_document(self):
        if not self.service or not self.flush_editor():
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Экспорт v2", "annotations.json", "JSON (*.json)"
        )
        if filename:
            document = self.service.document.model_copy(deep=True)
            if Path(filename).resolve() == self.document_path.resolve():
                self.save_async()
                return
            self.submit(
                lambda: self.repository.save(Path(filename), document),
                lambda _: self.status.setText("Экспорт разметки завершён"),
            )

    def export_training(self):
        if not self.service or not self.flush_editor():
            return
        duration, ok = QInputDialog.getDouble(
            self, "Обучающие окна", "Длительность, с (1 / 2 / 5 / 10 / своё)", 2, 0.1, 3600, 3
        )
        if not ok:
            return
        mode, ok = QInputDialog.getItem(
            self, "Агрегация", "Способ", ["weighted", "max", "largest_overlap"], 0, False
        )
        if not ok:
            return
        coverage, ok = QInputDialog.getDouble(
            self, "Покрытие", "Минимальная доля разметки", 1, 0.01, 1, 2
        )
        if not ok:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Manifest для prepare-dataset", "training-manifest.json", "JSON (*.json)"
        )
        if not filename:
            return
        document = self.service.document.model_copy(deep=True)

        additional, _ = QFileDialog.getOpenFileNames(
            self,
            "Дополнительные документы v2 (Отмена — только текущее видео)",
            filter="JSON (*.json)",
        )

        def export():
            documents = [document] + [self.repository.load(Path(name)) for name in additional]
            return AnnotationConverter().export_bundle(
                documents,
                Path(filename),
                self.config,
                segment_duration=duration,
                aggregation=mode,
                min_coverage=coverage,
            )

        def complete(result):
            if result["prepared_path"]:
                message = f"Trainer-датасет готов: {result['prepared_path']}"
            else:
                message = "Manifest сохранён; для train/val/test нужны ≥3 независимые группы."
            self.status.setText(
                f"{result['videos']} видео, {result['labelled']} размеченных окон. {message}"
            )

        self.submit(export, complete)

    def export_clip(self):
        if not self.service:
            return
        try:
            annotation = self.editor.value()
            AnnotationDocument.model_validate(
                self.service.document.model_dump() | {"annotations": [annotation]}
            )
        except ValueError as error:
            self.notify_error(str(error))
            return
        filename, _ = QFileDialog.getSaveFileName(self, "Экспорт клипа", "clip.mp4", "MP4 (*.mp4)")
        if filename:
            source = self.service.document.video_path
            video_id = self.service.document.video_id

            def export():
                from video_highlight.services.dataset_service import export_labelled_clip
                from video_highlight.storage.library import VideoLibrary

                library = VideoLibrary(self.config.storage.data_dir)
                metadata = (
                    library.get(video_id)
                    if (library.folder(video_id) / "metadata.json").exists()
                    else None
                )
                return export_labelled_clip(
                    source,
                    annotation,
                    video_id,
                    Path(filename),
                    self.config.runtime.ffmpeg,
                    metadata.game if metadata else "",
                    metadata.genre if metadata else "",
                    metadata.language if metadata else "",
                )

            self.submit(export, lambda path: self.status.setText(f"Клип сохранён: {path}"))

    def import_predictions(self):
        if not self.service:
            return
        filename, _ = QFileDialog.getOpenFileName(
            self, "Предсказания analyze", filter="JSON (*.json)"
        )
        if filename:
            expected = self.metadata.video_id

            def load():
                value = json.loads(Path(filename).read_text("utf-8"))
                if value["metadata"]["video_id"] != expected:
                    raise ValueError("Предсказания относятся к другому видео")
                return [
                    SegmentAnnotation(
                        start=p["start"],
                        end=p["end"],
                        importance=p["score"] * 4,
                        source=p["model_id"],
                        status="proposed",
                    )
                    for p in value["predictions"]
                ]

            def apply(items):
                if self.metadata.video_id != expected:
                    return
                self.service.commit(predictions=items)
                self.changed()

            self.submit(load, apply)

    def select_prediction(self, index):
        if not self.service or not self.flush_editor():
            return
        identifier = self.prediction_combo.itemData(index)
        value = next((a for a in self.service.document.predictions if a.id == identifier), None)
        if value:
            self.selected_prediction = identifier
            self.editor.load(value)
            self.timeline.selected_id = None
            self.timeline.selection = value.start, value.end
            self.timeline.update()
            self.playback.seek(value.start)

    def confirm_prediction(self):
        if not self.selected_prediction:
            return False
        try:
            value = self.editor.value().model_dump() | {"id": str(uuid4()), "status": "confirmed"}
            value["importance"] = round(value["importance"])
            annotation = SegmentAnnotation.model_validate(value)
            predictions = [
                a for a in self.service.document.predictions if a.id != self.selected_prediction
            ]
            self.service.commit(
                annotations=[*self.service.document.annotations, annotation],
                predictions=predictions,
            )
            self.clear_selection()
            self.changed()
            return True
        except ValueError as error:
            self.notify_error(str(error))
            return False

    def reject_prediction(self):
        if self.selected_prediction:
            predictions = [
                SegmentAnnotation.model_validate(a.model_dump() | {"status": "rejected"})
                if a.id == self.selected_prediction
                else a
                for a in self.service.document.predictions
            ]
            self.service.commit(predictions=predictions)
            self.clear_selection()
            self.changed()

    def eventFilter(self, watched, event):
        if event.type() != QEvent.Type.KeyPress or not self.isVisible():
            return False
        focus = QApplication.focusWidget()
        if isinstance(focus, (QLineEdit, QTextEdit, QAbstractSpinBox)):
            return False
        if QApplication.activeModalWidget() is not None:
            return False
        sequence = QKeySequence(event.keyCombination())
        action = next(
            (name for name, key in self.shortcuts.items() if QKeySequence(key) == sequence), None
        )
        if not action:
            return False
        if action.startswith("score"):
            self.editor.set_score(int(action[-1]))
        elif action.startswith("rate"):
            self.playback.set_rate(float(action[4:]))
        else:
            actions = {
                "play": self.playback.toggle,
                "back": lambda: self.playback.jump(-5),
                "forward": lambda: self.playback.jump(5),
                "back30": lambda: self.playback.jump(-30),
                "forward30": lambda: self.playback.jump(30),
                "back1": lambda: self.playback.jump(-1),
                "forward1": lambda: self.playback.jump(1),
                "home": lambda: self.playback.seek(0),
                "end": lambda: self.playback.seek(self.playback.duration),
                "in": self.mark_in,
                "out": self.mark_out,
                "climax": self.mark_climax,
                "save_interval": self.save_interval,
                "clear": self.escape,
                "loop": self.loop_button.click,
                "delete": self.delete_annotation,
                "undo": lambda: self.history(False),
                "redo": lambda: self.history(True),
                "save": self.save_async,
                "open": self.choose_video,
            }
            actions[action]()
        return True

    def escape(self):
        if self.video_widget.isFullScreen():
            self.video_widget.setFullScreen(False)
        else:
            self.clear_selection(discard=True)

    def request_close(self):
        if self.loading or not self.resolve_draft():
            return
        self.position_timer.stop()
        self.save_timer.stop()
        self.wave_cancel.set()
        self.closing = True
        self.setEnabled(False)
        self.save_async()

    def resolve_draft(self):
        """Switching source and closing must never silently discard a scored draft."""
        if not self.flush_editor():
            return False
        if self.editor.identifier is None and self.editor.score is not None:
            answer = QMessageBox.question(
                self,
                "Несохранённое выделение",
                "Сохранить текущий фрагмент?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
            )
            if answer == QMessageBox.StandardButton.Cancel:
                return False
            if answer == QMessageBox.StandardButton.Yes and not self.save_interval():
                return False
        return True
