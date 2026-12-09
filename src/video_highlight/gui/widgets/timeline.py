"""Painter-based timeline: seconds stay invariant under zoom, pan and resize."""

import heapq
import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QMenu, QWidget

from video_highlight.video.playback_controller import format_time

SCORE_COLORS = ["#77818f", "#4b91db", "#d4b943", "#e59143", "#47b984"]


class Timeline(QWidget):
    """One widget for all intervals, with non-destructive drag previews."""

    seek_requested = Signal(float, bool)
    selection_changed = Signal(float, float)
    selection_started = Signal()
    annotation_selected = Signal(str)
    annotation_moved = Signal(str, float, float)
    context_action = Signal(str, str)
    view_changed = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.duration, self.origin, self.span, self.position = 1.0, 0.0, 1.0, 0.0
        self.annotations = []
        self.predictions = []
        self.reviewed = []
        self.selected_id = None
        self.selection = None
        self.waveform = None
        self.drag = None
        self.rects = []
        self.lanes = {}
        self.lane_count = 1
        self.setMinimumHeight(190)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_duration(self, duration):
        self.duration = max(0.001, duration)
        self.set_view(0, self.duration)

    def set_view(self, origin, span):
        self.span = max(min(0.1, self.duration), min(self.duration, span))
        self.origin = max(0, min(self.duration - self.span, origin))
        self.view_changed.emit(self.origin, self.span)
        self.update()

    def zoom(self, factor, anchor=None):
        anchor = self.position if anchor is None else anchor
        fraction = (anchor - self.origin) / self.span
        span = self.span / factor
        self.set_view(anchor - fraction * span, span)

    def set_annotations(self, annotations):
        self.annotations = sorted(annotations, key=lambda a: a.start)
        busy, free = [], []
        allocated = 0
        self.lanes = {}
        for annotation in self.annotations:
            while busy and busy[0][0] <= annotation.start:
                _, lane = heapq.heappop(busy)
                heapq.heappush(free, lane)
            if free:
                lane = heapq.heappop(free)
            else:
                lane = allocated
                allocated += 1
            heapq.heappush(busy, (annotation.end, lane))
            self.lanes[annotation.id] = lane
        self.lane_count = max(1, allocated)
        self.setMinimumHeight(135 + self.lane_count * 26)
        self.update()

    def x_at(self, seconds):
        return (seconds - self.origin) / self.span * max(1, self.width())

    def time_at(self, x):
        return max(0, min(self.duration, self.origin + x / max(1, self.width()) * self.span))

    def set_position(self, seconds):
        self.position = seconds
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#151b26"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        interval = self.span / max(2, self.width() / 110)
        magnitude = 10 ** math.floor(math.log10(max(0.001, interval)))
        tick = next(
            (v * magnitude for v in (1, 2, 5, 10) if v * magnitude >= interval), 10 * magnitude
        )
        value = math.ceil(self.origin / tick) * tick
        while value <= self.origin + self.span + 1e-6:
            x = self.x_at(value)
            painter.setPen(QColor("#465269"))
            painter.drawLine(QPointF(x, 25), QPointF(x, self.height()))
            painter.setPen(QColor("#c1cad8"))
            painter.drawText(QPointF(x + 3, 19), format_time(value))
            value += tick
        painter.fillRect(QRectF(0, 30, self.width(), 15), QColor("#2b3545"))
        for reviewed in self.reviewed:
            painter.fillRect(
                QRectF(
                    self.x_at(reviewed.start),
                    30,
                    (reviewed.end - reviewed.start) / self.span * self.width(),
                    15,
                ),
                QColor("#49656b"),
            )
        painter.setPen(QColor("#b6c2d7"))
        painter.drawText(5, 42, "Видео / просмотрено")
        self.rects = []
        for annotation in self.annotations:
            if annotation.end < self.origin or annotation.start > self.origin + self.span:
                continue
            start, end = annotation.start, annotation.end
            if self.drag and self.drag.get("id") == annotation.id and "preview" in self.drag:
                start, end = self.drag["preview"]
            rect = QRectF(
                self.x_at(start),
                52 + self.lanes[annotation.id] * 26,
                max(2, self.x_at(end) - self.x_at(start)),
                22,
            )
            if not rect.intersects(QRectF(event.rect())):
                continue
            self.rects.append((rect, annotation))
            painter.setBrush(QColor(SCORE_COLORS[round(annotation.importance)]))
            painter.setPen(
                QPen(
                    QColor("white" if annotation.id == self.selected_id else "#182030"),
                    2 if annotation.id == self.selected_id else 1,
                )
            )
            painter.drawRoundedRect(rect, 3, 3)
            painter.setPen(QColor("#101723"))
            painter.drawText(
                rect.adjusted(7, 0, -3, 0),
                Qt.AlignmentFlag.AlignVCenter,
                f"{annotation.importance:g}  {annotation.description[:55]}",
            )
            for edge in (rect.left() + 3, rect.right() - 3):
                painter.drawLine(QPointF(edge, rect.top() + 4), QPointF(edge, rect.bottom() - 4))
            if annotation.climax_time is not None:
                x = self.x_at(annotation.climax_time)
                painter.setPen(QPen(QColor("#fff0c2"), 2))
                painter.drawLine(QPointF(x, rect.top() - 2), QPointF(x, rect.bottom() + 2))
        wave_y = 65 + self.lane_count * 26
        painter.setPen(QColor("#7f93ad"))
        painter.drawText(
            5, wave_y + 10, "Аудио" if self.waveform is not None else "Аудио: нет / рассчитывается"
        )
        if self.waveform is not None and len(self.waveform["min"]):
            lows, highs = self.waveform["min"], self.waveform["max"]
            count = len(lows)
            bin_seconds = self.waveform.get("bin_seconds", self.duration / count)
            painter.setPen(QColor("#64b9c7"))
            for x in range(self.width()):
                left = max(0, int(self.time_at(x) / bin_seconds))
                if left >= count:
                    continue
                right = max(left + 1, min(count, int(self.time_at(x + 1) / bin_seconds)))
                low, high = min(lows[left:right]), max(highs[left:right])
                painter.drawLine(
                    QPointF(x, wave_y + 30 - low * 22), QPointF(x, wave_y + 30 - high * 22)
                )
        if self.predictions:
            painter.setPen(QPen(QColor("#b98ee8"), 1.5))
            previous = None
            for prediction in self.predictions:
                if prediction.end < self.origin or prediction.start > self.origin + self.span:
                    continue
                point = QPointF(
                    self.x_at((prediction.start + prediction.end) / 2),
                    wave_y + 75 - prediction.importance / 4 * 20,
                )
                if previous is not None:
                    painter.drawLine(previous, point)
                previous = point
            painter.drawText(5, wave_y + 75, "Предсказания (0–1)")
        if self.selection:
            start, end = self.selection
            painter.fillRect(
                QRectF(
                    self.x_at(start),
                    47,
                    self.x_at(end) - self.x_at(start),
                    self.lane_count * 26 + 8,
                ),
                QColor(120, 190, 255, 45),
            )
            painter.setPen(QPen(QColor("#9ed2ff"), 2, Qt.PenStyle.DashLine))
            for boundary in self.selection:
                x = self.x_at(boundary)
                painter.drawLine(QPointF(x, 47), QPointF(x, wave_y))
        painter.setPen(QPen(QColor("#ff667d"), 2))
        x = self.x_at(self.position)
        painter.drawLine(QPointF(x, 23), QPointF(x, self.height()))

    def hit(self, point):
        return next(((r, a) for r, a in reversed(self.rects) if r.contains(point)), None)

    def mousePressEvent(self, event):
        point = event.position()
        time = self.time_at(point.x())
        if event.button() == Qt.MouseButton.MiddleButton:
            self.drag = {"mode": "pan", "x": point.x(), "origin": self.origin}
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        hit = self.hit(point)
        if hit:
            rect, annotation = hit
            mode = (
                "left"
                if abs(point.x() - rect.left()) < 7
                else "right"
                if abs(point.x() - rect.right()) < 7
                else "move"
            )
            self.drag = {
                "mode": mode,
                "id": annotation.id,
                "time": time,
                "original": (annotation.start, annotation.end),
            }
            self.selected_id = annotation.id
            self.annotation_selected.emit(annotation.id)
        elif point.y() >= 47 and point.y() < 60 + self.lane_count * 26:
            if self.selection and min(abs(point.x() - self.x_at(v)) for v in self.selection) < 7:
                boundary = min(
                    range(2), key=lambda i: abs(point.x() - self.x_at(self.selection[i]))
                )
                self.drag = {"mode": "selection_edge", "boundary": boundary}
            else:
                self.selection_started.emit()
                self.drag = {"mode": "select", "time": time}
                self.selected_id = None
                self.selection = (time, time)
        else:
            self.drag = {"mode": "seek"}
            self.seek_requested.emit(time, False)
        self.update()

    def mouseMoveEvent(self, event):
        point = event.position()
        time = self.time_at(point.x())
        if not self.drag:
            hit = self.hit(point)
            if hit:
                rect, a = hit
                self.setToolTip(
                    f"{format_time(a.start)} — {format_time(a.end)}\n"
                    f"{a.duration:.3f} с · Оценка {a.importance:g}\n"
                    f"{', '.join(a.categories)}\n{a.description[:200]}"
                )
                edge = min(abs(point.x() - rect.left()), abs(point.x() - rect.right())) < 7
                self.setCursor(
                    Qt.CursorShape.SizeHorCursor if edge else Qt.CursorShape.SizeAllCursor
                )
            else:
                self.setToolTip("")
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        mode = self.drag["mode"]
        if mode == "pan":
            self.set_view(
                self.drag["origin"] - (point.x() - self.drag["x"]) / self.width() * self.span,
                self.span,
            )
        elif mode == "seek":
            self.seek_requested.emit(time, False)
        elif mode == "select":
            self.selection = tuple(sorted((self.drag["time"], time)))
            self.selection_changed.emit(*self.selection)
        elif mode == "selection_edge":
            values = list(self.selection)
            values[self.drag["boundary"]] = time
            self.selection = tuple(sorted(values))
            self.selection_changed.emit(*self.selection)
        else:
            start, end = self.drag["original"]
            if mode == "left":
                start = min(time, end - 0.001)
            elif mode == "right":
                end = max(time, start + 0.001)
            else:
                delta = max(-start, min(self.duration - end, time - self.drag["time"]))
                start, end = start + delta, end + delta
            self.drag["preview"] = start, end
        self.update()

    def mouseReleaseEvent(self, event):
        if self.drag:
            if self.drag["mode"] == "seek":
                self.seek_requested.emit(self.time_at(event.position().x()), True)
            elif "preview" in self.drag and self.drag["preview"] != self.drag["original"]:
                self.annotation_moved.emit(self.drag["id"], *self.drag["preview"])
            self.drag = None
        self.update()

    def mouseDoubleClickEvent(self, event):
        hit = self.hit(event.position())
        if hit:
            self.annotation_selected.emit(hit[1].id)
            self.seek_requested.emit(hit[1].start, True)

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom(
                1.3 if event.angleDelta().y() > 0 else 1 / 1.3, self.time_at(event.position().x())
            )
            event.accept()
        elif event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.set_view(self.origin - event.angleDelta().y() / 120 * self.span * 0.1, self.span)
            event.accept()
        else:
            event.ignore()

    def contextMenuEvent(self, event):
        hit = self.hit(QPointF(event.pos()))
        identifier = hit[1].id if hit else ""
        if hit:
            self.annotation_selected.emit(identifier)
        menu = QMenu(self)
        for label, action in [(f"Оценка {i}", f"score:{i}") for i in range(5)] + [
            ("Сохранить выделение", "save"),
            ("Копировать", "copy"),
            ("Удалить", "delete"),
        ]:
            item = menu.addAction(label)
            item.triggered.connect(
                lambda checked=False, name=action: self.context_action.emit(name, identifier)
            )
        menu.exec(event.globalPos())
