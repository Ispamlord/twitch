"""Local collection workspace; media and dataset work run outside the GUI thread."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from video_highlight.services.dataset_service import DatasetService, WarningThresholds
from video_highlight.storage.json_store import save_json
from video_highlight.storage.library import Collection, VideoLibrary


class ScoreChart(QWidget):
    def __init__(self):
        super().__init__()
        self.counts = {}
        self.setMinimumHeight(110)

    def paintEvent(self, event):
        painter = QPainter(self)
        maximum = max(self.counts.values(), default=0) or 1
        width = self.width() / max(1, len(self.counts))
        for score, (label, count) in enumerate(self.counts.items()):
            height = int((self.height() - 35) * count / maximum)
            painter.fillRect(
                int(score * width + 15),
                self.height() - 25 - height,
                max(1, int(width - 30)),
                height,
                QColor("#528eab"),
            )
            painter.setPen(QColor("#e7edf6"))
            painter.drawText(int(score * width + 15), self.height() - 8, f"{label[:18]}: {count:g}")
        painter.end()


class LibraryPage(QWidget):
    open_video = Signal(object)
    idle = Signal()

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.config = config
        self.library = VideoLibrary(config.storage.data_dir, config.runtime.ffprobe)
        self.service = DatasetService(self.library, config.storage.cache_dir)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="library")
        self.future = None
        self.records = []
        self.collections = []
        self.threshold_path = config.storage.data_dir / "dataset-warnings.json"
        self.thresholds = (
            WarningThresholds.model_validate_json(self.threshold_path.read_text("utf-8"))
            if self.threshold_path.exists()
            else WarningThresholds()
        )
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.collection = QComboBox()
        row.addWidget(self.collection, 1)
        for title, action in [
            ("Создать датасет", self.create_collection),
            ("Переименовать", self.rename_collection),
            ("Обновить", self.refresh),
        ]:
            button = QPushButton(title)
            button.clicked.connect(action)
            row.addWidget(button)
        layout.addLayout(row)
        self.collection.currentIndexChanged.connect(self.refresh)
        row = QHBoxLayout()
        for title, action in [
            ("Добавить видео", self.add_files),
            ("Импорт пакета", self.import_bundle),
            ("Метаданные", self.edit_metadata),
            ("Восстановить путь", self.relink),
            ("В датасет…", self.add_to_collection),
            ("Убрать из датасета", self.remove_from_collection),
        ]:
            button = QPushButton(title)
            button.clicked.connect(action)
            row.addWidget(button)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.filters = {}
        for key, title in [
            ("game", "Игра"),
            ("genre", "Жанр"),
            ("language", "Язык"),
            ("streamer_id", "Стример"),
            ("category", "Категория (ID)"),
        ]:
            edit = QLineEdit()
            edit.setPlaceholderText(title)
            edit.returnPressed.connect(self.refresh)
            row.addWidget(edit)
            self.filters[key] = edit
        self.score = QComboBox()
        self.score.addItem("Все оценки", None)
        for score in range(5):
            self.score.addItem(str(score), score)
        row.addWidget(self.score)
        self.completion = QComboBox()
        for title, value in [
            ("Все статусы", ""),
            ("Не начато", "not_started"),
            ("В работе", "in_progress"),
            ("Завершено", "completed"),
        ]:
            self.completion.addItem(title, value)
        row.addWidget(self.completion)
        apply = QPushButton("Фильтр")
        apply.clicked.connect(self.refresh)
        row.addWidget(apply)
        layout.addLayout(row)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["Видео", "Игра", "Жанр", "Язык", "Стример", "Сессия", "Статус"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.cellDoubleClicked.connect(self.open_selected)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.stats = QTextBrowser()
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.table)
        splitter.addWidget(self.stats)
        layout.addWidget(splitter, 1)
        self.chart = ScoreChart()
        self.chart_selector = QComboBox()
        for title, key in [
            ("Количество по оценкам", "score_counts"),
            ("Секунды по оценкам", "score_seconds"),
            ("Категории", "categories"),
            ("Игры", "game"),
            ("Жанры", "genre"),
            ("Языки", "language"),
        ]:
            self.chart_selector.addItem(title, key)
        self.chart_selector.currentIndexChanged.connect(self.update_chart)
        self.current_stats = {}
        layout.addWidget(self.chart_selector)
        layout.addWidget(self.chart)
        row = QHBoxLayout()
        for title, action in [
            ("Размечать", self.open_selected),
            ("Пороги предупреждений", self.configure_warnings),
            ("Снимок версии", self.snapshot),
            ("Экспорт JSON", self.export_json),
            ("Экспорт с видео", self.export_full),
        ]:
            button = QPushButton(title)
            button.clicked.connect(action)
            row.addWidget(button)
        layout.addLayout(row)
        self.status = QLabel(
            "Двойной щелчок открывает разметку. Фильтры применяются к таблице; "
            "статистика — ко всему датасету."
        )
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(80)
        self.reload_collections()
        self.refresh()

    def submit(self, function, callback=None):
        if self.future is not None:
            return
        self.setEnabled(False)
        self.status.setText("Выполняется…")
        self.callback = callback
        self.future = self.executor.submit(function)

    def poll(self):
        if self.future is None or not self.future.done():
            return
        future, callback = self.future, self.callback
        self.future = None
        self.setEnabled(True)
        try:
            value = future.result()
            self.status.setText("Готово")
            if callback:
                callback(value)
        except Exception as error:
            self.status.setText(str(error))
            QMessageBox.warning(self, "Библиотека", str(error))
        if self.future is None:
            self.idle.emit()

    def shutdown(self):
        self.timer.stop()
        self.executor.shutdown(wait=False)

    def reload_collections(self, selected=None):
        selected = selected or self.collection.currentData()
        self.collections = self.library.collections()
        self.collection.blockSignals(True)
        self.collection.clear()
        self.collection.addItem("Вся библиотека", None)
        for item in self.collections:
            self.collection.addItem(item.name, item.id)
        self.collection.setCurrentIndex(max(0, self.collection.findData(selected)))
        self.collection.blockSignals(False)

    def current_collection(self):
        return next((c for c in self.collections if c.id == self.collection.currentData()), None)

    def identifiers(self):
        collection = self.current_collection()
        return (
            list(collection.video_ids)
            if collection
            else self.library.identifiers()
        )

    def selected_ids(self):
        return [
            self.table.item(i.row(), 0).data(Qt.ItemDataRole.UserRole)
            for i in self.table.selectionModel().selectedRows()
        ]

    def refresh(self, *_):
        filters = {key: edit.text().strip() for key, edit in self.filters.items()}
        filters.update(
            score=self.score.currentData(), annotation_status=self.completion.currentData()
        )
        identifiers = self.identifiers()
        self.submit(
            lambda: (
                self.service.filter_records(identifiers, filters),
                self.service.statistics(identifiers, self.thresholds),
            ),
            self.show_records,
        )

    def show_records(self, result):
        self.records, stats = result
        self.table.setRowCount(len(self.records))
        for row, record in enumerate(self.records):
            for col, value in enumerate(
                [
                    record.path.name,
                    record.game,
                    record.genre,
                    record.language,
                    record.streamer_id,
                    record.session_id,
                    record.annotation_status,
                ]
            ):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, record.video_id)
                item.setToolTip(str(record.path))
                self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        distributions = "\n\n".join(
            title + ":\n" + ", ".join(f"{name}: {count:g}" for name, count in stats[key].items())
            for title, key in [
                ("Количество по оценкам", "score_counts"),
                ("Длительность по оценкам (с)", "score_seconds"),
                ("Категории (ID)", "categories"),
                ("Игры", "game"),
                ("Жанры", "genre"),
                ("Языки", "language"),
            ]
        )
        self.stats.setPlainText(
            f"Видео: {stats['videos']} · события: {stats['events']} · "
            f"хайлайты 3–4: {stats['highlights_3_4']}\n"
            f"Длительность: {stats['duration']:.1f} с · "
            f"просмотрено: {stats['reviewed_seconds']:.1f} с · "
            f"размечено: {stats['labelled_seconds']:.1f} с ({stats['coverage_percent']:.1f}%)\n"
            f"Окна по 2 с: {stats['segments']} · размечено: {stats['labelled_segments']} · "
            f"положительные: {stats['positive']} · отрицательные: {stats['negative']}\n"
            f"Независимые стримеры: {stats['independent_streamer_id']} · "
            f"сессии: {stats['independent_session_id']} · "
            f"игры: {stats['independent_game']} · жанры: {stats['independent_genre']}\n"
            f"Исходники: {stats['source_bytes'] / 2**20:.2f} МиБ · "
            f"общий кеш приложения: {stats['global_cache_bytes'] / 2**20:.2f} МиБ\n"
            f"Признаки датасета: {stats['dataset_feature_cache_bytes'] / 2**20:.2f} МиБ · "
            f"старый кеш без привязки: {stats['unindexed_feature_cache_bytes'] / 2**20:.2f} МиБ\n"
            + "\n".join(stats["warnings"])
            + "\n\n"
            + distributions
        )
        self.current_stats = stats
        self.update_chart()

    def update_chart(self, *_):
        self.chart.counts = self.current_stats.get(self.chart_selector.currentData(), {})
        self.chart.update()

    def after_change(self, _=None):
        self.reload_collections()
        self.refresh()

    def add_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Добавить видео", filter="Video (*.mp4 *.mkv *.mov *.avi *.webm)"
        )
        if not files:
            return
        mode, ok = QInputDialog.getItem(
            self, "Хранение", "Режим", ["Ссылка на оригинал", "Копия в библиотеку"], 0, False
        )
        if ok:
            self.submit(
                lambda: [
                    self.library.add(Path(p), "copy" if mode.startswith("Копия") else "reference")
                    for p in files
                ],
                self.after_change,
            )

    def import_bundle(self):
        directory = QFileDialog.getExistingDirectory(self, "Папка полного экспортированного пакета")
        if directory:
            self.submit(lambda: self.library.import_bundle(Path(directory)), self.after_change)

    def open_selected(self, *_):
        selected = self.selected_ids()
        if selected:
            self.open_video.emit(self.library.get(selected[0]).path)

    def edit_metadata(self):
        identifiers = self.selected_ids()
        if not identifiers:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Метаданные · пустое поле при массовой правке = оставить")
        form = QFormLayout(dialog)
        fields = {}
        record = self.library.get(identifiers[0])
        for key in sorted(self.library.editable_fields):
            value = getattr(record, key)
            edit = QLineEdit(str(value) if len(identifiers) == 1 and value is not None else "")
            edit.setObjectName(key)
            form.addRow(key, edit)
            fields[key] = edit
        form.addRow(
            QLabel("has_*: true / false / пусто. Статус: not_started / in_progress / completed")
        )
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            changes = {
                key: edit.text().strip()
                for key, edit in fields.items()
                if len(identifiers) == 1 or edit.text().strip()
            }
            for key in ("has_facecam", "has_microphone"):
                if key in changes and not changes[key]:
                    changes[key] = None
            self.submit(lambda: self.library.update(identifiers, changes), self.after_change)

    def relink(self):
        selected = self.selected_ids()
        if len(selected) != 1:
            return
        filename, _ = QFileDialog.getOpenFileName(self, "Новый путь к тому же видео")
        if filename:
            self.submit(lambda: self.library.relink(selected[0], Path(filename)), self.after_change)

    def create_collection(self):
        name, ok = QInputDialog.getText(self, "Датасет", "Название")
        if ok and name.strip():
            collection = Collection(id=str(uuid4()), name=name.strip())
            self.library.save_collection(collection)
            self.reload_collections(collection.id)
            self.refresh()

    def rename_collection(self):
        collection = self.current_collection()
        if collection:
            name, ok = QInputDialog.getText(self, "Датасет", "Название", text=collection.name)
            if ok and name.strip():
                collection.name = name.strip()
                self.library.save_collection(collection)
                self.after_change()

    def add_to_collection(self):
        selected = self.selected_ids()
        if not selected or not self.collections:
            return
        choices = [f"{c.name} · {c.id[:8]}" for c in self.collections]
        name, ok = QInputDialog.getItem(self, "Добавить", "Датасет", choices, 0, False)
        if ok:
            collection = self.collections[choices.index(name)]
            collection.video_ids = list(dict.fromkeys([*collection.video_ids, *selected]))
            self.library.save_collection(collection)
            self.after_change()

    def remove_from_collection(self):
        collection = self.current_collection()
        if collection:
            selected = set(self.selected_ids())
            collection.video_ids = [i for i in collection.video_ids if i not in selected]
            self.library.save_collection(collection)
            self.after_change()

    def configure_warnings(self):
        value, ok = QInputDialog.getMultiLineText(
            self, "Пороги", "JSON", self.thresholds.model_dump_json(indent=2)
        )
        if ok:
            try:
                thresholds = WarningThresholds.model_validate_json(value)
                save_json(self.threshold_path, thresholds.model_dump())
                self.thresholds = thresholds
                self.refresh()
            except ValueError as error:
                QMessageBox.warning(self, "Пороги", str(error))

    def snapshot(self):
        collection = self.current_collection()
        if collection:
            config = self.config.model_dump(mode="json") | {
                "annotation_conversion": {
                    "segment_duration": 2,
                    "aggregation": "weighted",
                    "min_coverage": 1,
                    "binary_threshold": 0.5,
                }
            }
            self.submit(
                lambda: self.service.snapshot(collection.model_copy(deep=True), config),
                lambda path: self.status.setText(f"Версия сохранена: {path}"),
            )

    def export_json(self):
        self.export(False)

    def export_full(self):
        self.export(True)

    def export(self, include_video):
        parent = QFileDialog.getExistingDirectory(self, "Родительская папка экспорта")
        if not parent:
            return
        name, ok = QInputDialog.getText(self, "Экспорт", "Имя новой папки", text="dataset-export")
        if ok and name and Path(name).name == name and name not in (".", ".."):
            identifiers = self.identifiers()
            self.submit(
                lambda: self.service.export_dataset(
                    identifiers, Path(parent) / name, include_video
                ),
                lambda path: self.status.setText(f"Экспорт сохранён: {path}"),
            )
