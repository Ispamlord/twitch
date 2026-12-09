"""Background inference worker shared by the desktop application."""

from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, Signal, Slot

from video_highlight.core.config import AppConfig


class AnalysisWorker(QObject):
    """Cooperative cancellation; never terminate a QThread forcibly."""

    progress = Signal(int, int)
    result = Signal(object)
    error = Signal(str)
    finished = Signal()

    def __init__(self, video: Path, checkpoint: Path, output: Path, config: AppConfig):
        super().__init__()
        self.video, self.checkpoint, self.output, self.config = video, checkpoint, output, config
        self.cancel = Event()

    @Slot()
    def run(self):
        try:
            from video_highlight.inference.pipeline import InferencePipeline
            from video_highlight.training.checkpoint import load_model

            model, saved, payload = load_model(self.checkpoint)
            self.config.model, self.config.video = saved.model, saved.video
            result = InferencePipeline(
                model, self.config, payload["trained_for_highlights"]
            ).analyze(self.video, self.output, self.cancel, self.progress.emit)
            from video_highlight.evaluation.reports import plot_scores

            plot_scores(result, self.output.with_suffix(".png"))
            self.result.emit(result)
        except Exception as error:
            import logging

            logging.getLogger(__name__).exception("GUI analysis failed")
            self.error.emit(str(error))
        finally:
            self.finished.emit()
