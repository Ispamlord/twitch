"""Playback controls bind to one PlaybackController."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from video_highlight.video.playback_controller import format_time, parse_time


class SeekSlider(QSlider):
    """Click anywhere to seek, with standard dragging retained."""

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.setValue(round(self.maximum() * event.position().x() / max(1, self.width())))
            self.sliderMoved.emit(self.value())
        super().mousePressEvent(event)


class PlaybackControls(QWidget):
    def __init__(self, controller, fullscreen, parent=None):
        super().__init__(parent)
        self.controller = controller
        layout = QVBoxLayout(self)
        self.time = QLabel("00:00:00.000 / 00:00:00.000")
        self.seek_bar = SeekSlider(Qt.Orientation.Horizontal)
        self.seek_bar.setRange(0, 1000000)
        self.seek_bar.sliderMoved.connect(
            lambda value: controller.scrub(value / 1000000 * controller.duration)
        )
        self.seek_bar.sliderReleased.connect(
            lambda: controller.scrub(self.seek_bar.value() / 1000000 * controller.duration, True)
        )
        layout.addWidget(self.seek_bar)
        row = QHBoxLayout()
        for text, action in [
            ("▶ / Ⅱ", controller.toggle),
            ("■", controller.stop),
            ("Начало", lambda: controller.seek(0)),
            ("Конец", lambda: controller.seek(controller.duration)),
        ]:
            button = QPushButton(text)
            button.clicked.connect(action)
            row.addWidget(button)
        row.addWidget(self.time)
        self.exact = QLineEdit()
        self.exact.setPlaceholderText("HH:MM:SS.mmm ↵")
        self.exact.setMaximumWidth(145)
        self.exact.returnPressed.connect(self.seek_exact)
        row.addWidget(self.exact)
        layout.addLayout(row)
        row = QHBoxLayout()
        for seconds in (-30, -10, -5, -1, 1, 5, 10, 30):
            button = QPushButton(f"{seconds:+}с")
            button.clicked.connect(lambda checked=False, step=seconds: controller.jump(step))
            row.addWidget(button)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.rates = QButtonGroup(self)
        self.rate_buttons = {}
        for speed in (0.5, 1, 2, 4):
            button = QPushButton(f"{speed}×")
            button.setCheckable(True)
            button.setChecked(speed == 1)
            button.clicked.connect(lambda checked=False, rate=speed: controller.set_rate(rate))
            self.rates.addButton(button)
            self.rate_buttons[speed] = button
            row.addWidget(button)
        controller.rate_changed.connect(self.rate_changed)
        volume = QSlider(Qt.Orientation.Horizontal)
        volume.setRange(0, 100)
        volume.setValue(100)
        volume.setMaximumWidth(100)
        volume.valueChanged.connect(lambda value: controller.audio.setVolume(value / 100))
        row.addWidget(QLabel("Громкость"))
        row.addWidget(volume)
        mute = QPushButton("Без звука")
        mute.setCheckable(True)
        mute.toggled.connect(controller.audio.setMuted)
        row.addWidget(mute)
        full = QPushButton("Полный экран")
        full.clicked.connect(fullscreen)
        row.addWidget(full)
        layout.addLayout(row)
        controller.position_changed.connect(self.update_position)
        controller.duration_changed.connect(lambda _: self.update_position(controller.position))

    def seek_exact(self):
        try:
            self.controller.seek(parse_time(self.exact.text()))
        except ValueError as error:
            self.controller.error.emit(str(error))

    def rate_changed(self, speed):
        if speed in self.rate_buttons:
            self.rate_buttons[speed].setChecked(True)

    def update_position(self, seconds):
        self.time.setText(f"{format_time(seconds)} / {format_time(self.controller.duration)}")
        if not self.seek_bar.isSliderDown():
            self.seek_bar.setValue(round(seconds / max(0.001, self.controller.duration) * 1000000))
