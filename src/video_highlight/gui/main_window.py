"""Desktop shell retaining inference while integrating the annotation workspace."""

import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QWidget,
)

from video_highlight.core.config import AppConfig
from video_highlight.gui.pages.annotation_page import AnnotationPage
from video_highlight.gui.pages.library_page import LibraryPage
from video_highlight.gui.workers import AnalysisWorker


class MainWindow(QMainWindow):
    """Both tabs share the chosen source; domain logic stays independent of Qt."""

    def __init__(self, config: AppConfig):
        super().__init__()
        self.config = config
        self.video = None
        self.thread = None
        self.safe_close = False
        self.waiting_for_library = False
        self.setWindowTitle("VideoHighlightAI · Разметка видеозаписей")
        self.resize(1440, 1000)
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.annotation_page = AnnotationPage(config)
        self.annotation_page.video_opened.connect(self.set_video)
        self.annotation_page.ready_to_close.connect(self.finish_close)
        self.tabs.addTab(self.annotation_page, "Разметка")
        self.library_page = LibraryPage(config)
        self.library_page.open_video.connect(self.open_library_video)
        self.library_page.idle.connect(self.library_idle)
        self.tabs.addTab(self.library_page, "Библиотека и датасеты")
        analysis = QWidget()
        form = QFormLayout(analysis)
        self.video_label = QLabel("Откройте видео на вкладке «Разметка»")
        form.addRow(self.video_label)
        self.checkpoint = QLineEdit()
        choose = QPushButton("Выбрать checkpoint")
        choose.clicked.connect(self.choose_checkpoint)
        form.addRow(choose, self.checkpoint)
        self.device = QComboBox()
        self.device.addItems(["auto", "cpu", "cuda:0", "mps"])
        form.addRow("Устройство", self.device)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0, 1)
        self.threshold.setSingleStep(0.05)
        self.threshold.setValue(config.highlights.score_threshold)
        form.addRow("Порог", self.threshold)
        self.run_button = QPushButton("Анализировать")
        self.run_button.clicked.connect(self.start_analysis)
        stop = QPushButton("Остановить")
        stop.clicked.connect(self.cancel_analysis)
        form.addRow(self.run_button, stop)
        self.progress = QProgressBar()
        form.addRow(self.progress)
        self.highlights = QListWidget()
        self.highlights.itemClicked.connect(self.show_highlight)
        form.addRow(self.highlights)
        self.tabs.addTab(analysis, "Анализ")
        self.tabs.currentChanged.connect(self.tab_changed)
        self.statusBar().showMessage(
            "Обучение и сравнение — CLI · Разметка сохраняется автоматически"
        )

    def tab_changed(self, index):
        if self.tabs.widget(index) is self.library_page:
            self.annotation_page.switch_after_save(self.library_page.refresh)

    def open_library_video(self, path):
        self.tabs.setCurrentWidget(self.annotation_page)
        self.annotation_page.open_video(path)

    def set_video(self, path):
        self.video = path
        self.video_label.setText(str(path))

    def choose_checkpoint(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Checkpoint", filter="PyTorch (*.pt)")
        if filename:
            self.checkpoint.setText(filename)

    def start_analysis(self):
        if self.video is None or not self.checkpoint.text():
            QMessageBox.warning(self, "Анализ", "Выберите видео и обученный checkpoint")
            return
        output, _ = QFileDialog.getSaveFileName(
            self, "Результаты", "predictions.json", "JSON (*.json)"
        )
        if not output:
            return
        config = self.config.model_copy(deep=True)
        config.runtime.device = self.device.currentText()
        config.highlights.score_threshold = self.threshold.value()
        self.thread = QThread(self)
        self.worker = AnalysisWorker(self.video, Path(self.checkpoint.text()), Path(output), config)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.update_progress)
        self.worker.result.connect(self.show_result)
        self.worker.error.connect(lambda text: QMessageBox.warning(self, "Ошибка", text))
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.analysis_finished)
        self.run_button.setEnabled(False)
        self.thread.start()

    def update_progress(self, current, total):
        self.progress.setRange(0, total)
        self.progress.setValue(current)

    def show_result(self, result):
        self.highlights.clear()
        for value in result["highlights"]:
            self.highlights.addItem(
                f"{value['start']:.2f}–{value['end']:.2f} с | {value['score']:.3f}"
            )
            self.highlights.item(self.highlights.count() - 1).setData(
                Qt.ItemDataRole.UserRole, value["start"]
            )
        self.statusBar().showMessage(
            "JSON/CSV/PNG сохранены. Загрузите JSON в дорожку предсказаний."
        )

    def show_highlight(self, item):
        self.tabs.setCurrentIndex(0)
        self.annotation_page.playback.seek(item.data(Qt.ItemDataRole.UserRole))

    def analysis_finished(self):
        self.thread.deleteLater()
        self.thread = None
        self.run_button.setEnabled(True)

    def cancel_analysis(self):
        if self.thread is not None:
            self.worker.cancel.set()

    def finish_close(self):
        self.library_page.shutdown()
        self.safe_close = True
        self.close()

    def library_idle(self):
        if self.waiting_for_library:
            self.waiting_for_library = False
            QTimer.singleShot(0, self.close)

    def closeEvent(self, event):
        if self.safe_close:
            event.accept()
        elif self.thread is not None:
            self.cancel_analysis()
            self.statusBar().showMessage("Остановка анализа… Закройте окно после завершения.")
            event.ignore()
        elif self.library_page.future is not None:
            self.waiting_for_library = True
            self.statusBar().showMessage("Завершение операции библиотеки перед закрытием…")
            self.library_page.poll()
            event.ignore()
        else:
            event.ignore()
            self.annotation_page.request_close()


def configure_style(app: QApplication) -> None:
    """Shared desktop appearance, also used by UI rendering tests."""
    app.setStyle("Fusion")
    app.setStyleSheet(
        "QWidget {background:#181c25; color:#e7edf6;}"
        "QPushButton {background:#33445e; padding:5px; border-radius:4px;}"
        "QPushButton:checked {background:#407f9b; border:1px solid #8ed6ed;}"
        "QLineEdit,QTextEdit,QListWidget,QTableView {background:#222a38;}"
        "QSplitter::handle {background:#3c4a60;}"
    )


def run_gui(config: AppConfig) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    configure_style(app)
    window = MainWindow(config)
    window.show()
    return app.exec()
