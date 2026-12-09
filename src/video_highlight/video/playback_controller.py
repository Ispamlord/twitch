"""QtMultimedia playback adapter; seconds at the boundary, milliseconds only in Qt."""

from pathlib import Path

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer


def format_time(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, rest = divmod(milliseconds, 3600000)
    minutes, rest = divmod(rest, 60000)
    seconds, milliseconds = divmod(rest, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}.{milliseconds:03}"


def parse_time(text: str) -> float:
    parts = text.strip().split(":")
    if len(parts) != 3:
        raise ValueError("Используйте формат HH:MM:SS.mmm")
    hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
    import math

    if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60 or not math.isfinite(seconds):
        raise ValueError("Некорректное время")
    return hours * 3600 + minutes * 60 + seconds


class PlaybackController(QObject):
    """Media backend owns the position. UI setters never emit fake playback ticks."""

    position_changed = Signal(float)
    duration_changed = Signal(float)
    rate_changed = Signal(float)
    error = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.player.positionChanged.connect(self._position)
        self.player.durationChanged.connect(lambda value: self.duration_changed.emit(value / 1000))
        self.player.playbackRateChanged.connect(self.rate_changed)
        self.player.errorOccurred.connect(lambda *_: self.error.emit(self.player.errorString()))
        self.player.mediaStatusChanged.connect(self._loaded)
        self.selection: tuple[float, float] | None = None
        self.loop = False
        self.playing_selection = False
        self.pending_position = 0.0
        self.restore_pending = False
        self.requested_rate = 1.0
        self.seek_timer = QTimer(self)
        self.seek_timer.setSingleShot(True)
        self.seek_timer.setInterval(65)
        self.seek_timer.timeout.connect(lambda: self.seek(self._pending_seek))
        self._pending_seek = 0.0

    @property
    def position(self) -> float:
        return self.player.position() / 1000

    @property
    def duration(self) -> float:
        return self.player.duration() / 1000

    def open(self, path: Path, position: float = 0, speed: float = 1) -> None:
        self.player.stop()
        self.playing_selection = False
        self.selection = None
        self.pending_position = position
        self.restore_pending = True
        self.requested_rate = speed
        self.player.setSource(QUrl.fromLocalFile(str(path.resolve())))

    def _loaded(self, status) -> None:
        if status == QMediaPlayer.MediaStatus.LoadedMedia and self.restore_pending:
            self.restore_pending = False
            self.set_rate(self.requested_rate)
            self.player.pause()
            self.seek(self.pending_position)

    def set_rate(self, speed: float) -> None:
        if speed not in (0.5, 1, 2, 4):
            raise ValueError("Поддерживаются скорости 0.5×, 1×, 2×, 4×")
        self.requested_rate = speed
        self.player.setPlaybackRate(speed)
        if abs(self.player.playbackRate() - speed) > 0.01:
            self.error.emit(f"Видеобэкенд не принял скорость {speed}×")

    def seek(self, seconds: float) -> None:
        self.seek_timer.stop()
        if self.restore_pending:
            self.pending_position = max(0, seconds)
            return
        self.player.setPosition(round(max(0, min(self.duration, seconds)) * 1000))

    def scrub(self, seconds: float, final: bool = False) -> None:
        self._pending_seek = seconds
        if final:
            self.seek(seconds)
        elif not self.seek_timer.isActive():
            self.seek_timer.start()

    def jump(self, seconds: float) -> None:
        self.playing_selection = False
        self.seek(self.position + seconds)

    def toggle(self) -> None:
        if self.player.isPlaying():
            self.player.pause()
        else:
            self.player.play()

    def stop(self) -> None:
        self.playing_selection = False
        self.player.stop()

    def play_selection(self, start: float, end: float, loop: bool = False) -> None:
        if not 0 <= start < end <= self.duration + 0.01:
            raise ValueError("Задайте корректные границы выделения")
        self.selection, self.loop, self.playing_selection = (start, end), loop, True
        self.seek(start)
        self.player.play()

    def _position(self, milliseconds: int) -> None:
        position = milliseconds / 1000
        self.position_changed.emit(position)
        if self.playing_selection and self.selection and position >= self.selection[1]:
            if self.loop:
                self.seek(self.selection[0])
                self.player.play()
            else:
                self.playing_selection = False
                self.player.pause()
                self.seek(self.selection[1])

    def close(self) -> None:
        self.seek_timer.stop()
        self.playing_selection = False
        self.restore_pending = False
        self.player.stop()
        self.player.setVideoSink(None)
        self.player.setSource(QUrl())
