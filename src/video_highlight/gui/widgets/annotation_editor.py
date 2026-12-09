"""Non-modal interval editor; optional fields stay optional."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from video_highlight.core.entities import SegmentAnnotation

from .timeline import SCORE_COLORS


class AnnotationEditor(QWidget):
    changed = Signal()
    save_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.identifier = None
        self.original = None
        self.loading = False
        self.score = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.length = QLabel("2.000 с")
        self.start, self.end = QDoubleSpinBox(), QDoubleSpinBox()
        for box in (self.start, self.end):
            box.setRange(0, 36000000)
            box.setDecimals(3)
            box.setSingleStep(0.1)
            box.valueChanged.connect(self.notify)
        self.end.setValue(2)
        form.addRow("Начало, с", self.start)
        form.addRow("Окончание, с", self.end)
        form.addRow("Длительность", self.length)
        layout.addLayout(form)
        row = QHBoxLayout()
        self.score_group = QButtonGroup(self)
        self.scores = []
        for score, color in enumerate(SCORE_COLORS):
            button = QPushButton(str(score))
            button.setCheckable(True)
            button.setStyleSheet(
                f"QPushButton {{border:2px solid {color};}} "
                f"QPushButton:checked {{background:{color};color:#101722;}}"
            )
            button.clicked.connect(lambda checked=False, value=score: self.set_score(value))
            self.score_group.addButton(button)
            self.scores.append(button)
            row.addWidget(button)
        layout.addWidget(QLabel("Оценка интересности (обязательно)"))
        layout.addLayout(row)
        self.categories = QListWidget()
        self.categories.setMaximumHeight(125)
        self.categories.itemChanged.connect(self.notify)
        layout.addWidget(QLabel("Категории (можно несколько)"))
        layout.addWidget(self.categories)
        self.description, self.reason = QTextEdit(), QTextEdit()
        self.description.setPlaceholderText("Что произошло? Необязательно")
        self.reason.setPlaceholderText("Почему это интересно? Необязательно")
        for edit in (self.description, self.reason):
            edit.setMaximumHeight(65)
            edit.textChanged.connect(self.notify)
            layout.addWidget(edit)
        form = QFormLayout()
        self.climax, self.context_start, self.context_end = QLineEdit(), QLineEdit(), QLineEdit()
        for label, edit in [
            ("Кульминация, с", self.climax),
            ("Контекст от, с", self.context_start),
            ("Контекст до, с", self.context_end),
        ]:
            edit.setPlaceholderText("Не задано")
            edit.textChanged.connect(self.notify)
            form.addRow(label, edit)
        self.annotator = QLineEdit("local")
        self.annotator.textChanged.connect(self.notify)
        form.addRow("Разметчик", self.annotator)
        layout.addLayout(form)
        save = QPushButton("Сохранить фрагмент · Enter")
        save.clicked.connect(self.save_requested)
        layout.addWidget(save)
        layout.addStretch()

    def notify(self, *_):
        self.length.setText(f"{self.end.value() - self.start.value():.3f} с")
        if not self.loading:
            self.changed.emit()

    def set_score(self, score: int):
        self.score = score
        self.scores[score].setChecked(True)
        self.notify()

    def set_categories(self, categories: dict[str, str]):
        selected = self.selected_categories()
        self.loading = True
        self.categories.clear()
        for identifier, title in categories.items():
            item = QListWidgetItem(title)
            item.setData(Qt.ItemDataRole.UserRole, identifier)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if identifier in selected else Qt.CheckState.Unchecked
            )
            self.categories.addItem(item)
        self.loading = False

    def selected_categories(self):
        return [
            self.categories.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.categories.count())
            if self.categories.item(i).checkState() == Qt.CheckState.Checked
        ]

    def load(self, annotation: SegmentAnnotation | None, start=0.0, end=2.0):
        self.loading = True
        self.original = annotation
        self.identifier = annotation.id if annotation else None
        self.start.setValue(annotation.start if annotation else start)
        self.end.setValue(annotation.end if annotation else end)
        self.score = annotation.importance if annotation else None
        self.score_group.setExclusive(False)
        for index, button in enumerate(self.scores):
            button.setChecked(self.score == index)
        self.score_group.setExclusive(True)
        for index in range(self.categories.count()):
            item = self.categories.item(index)
            checked = (
                annotation is not None
                and item.data(Qt.ItemDataRole.UserRole) in annotation.categories
            )
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self.description.setPlainText(annotation.description if annotation else "")
        self.reason.setPlainText(annotation.reason if annotation else "")
        for name in ("climax_time", "context_start", "context_end"):
            edit = self.climax if name == "climax_time" else getattr(self, name)
            value = getattr(annotation, name) if annotation else None
            edit.setText(str(value) if value is not None else "")
        self.annotator.setText(annotation.annotator_id if annotation else "local")
        self.loading = False

    def value(self) -> SegmentAnnotation:
        if self.score is None:
            raise ValueError("Выберите оценку от 0 до 4")
        values = self.original.model_dump() if self.original else {}
        optional = {}
        for name, edit in [
            ("climax_time", self.climax),
            ("context_start", self.context_start),
            ("context_end", self.context_end),
        ]:
            optional[name] = float(edit.text()) if edit.text().strip() else None
        return SegmentAnnotation.model_validate(
            values
            | optional
            | {
                "start": self.start.value(),
                "end": self.end.value(),
                "importance": self.score,
                "categories": self.selected_categories(),
                "description": self.description.toPlainText(),
                "reason": self.reason.toPlainText(),
                "annotator_id": self.annotator.text() or "local",
            }
        )
