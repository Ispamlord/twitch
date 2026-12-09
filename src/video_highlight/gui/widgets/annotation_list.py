"""Model/view table: no widget per annotation, numeric sorting and stable IDs."""

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableView

from video_highlight.video.playback_controller import format_time

from .timeline import SCORE_COLORS


class AnnotationTableModel(QAbstractTableModel):
    headers = ["№", "Начало", "Конец", "Длительность", "Оценка", "Категории", "Описание", "Статус"]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items = []
        self.category_titles = {}

    def set_items(self, items):
        self.beginResetModel()
        self.items = list(items)
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.items)

    def columnCount(self, parent=QModelIndex()):
        return len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.headers[section]

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        a = self.items[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return [
                index.row() + 1,
                format_time(a.start),
                format_time(a.end),
                f"{a.duration:.3f}",
                f"{a.importance:g}",
                ", ".join(self.category_titles.get(c, c) for c in a.categories),
                a.description,
                a.status,
            ][index.column()]
        if role == Qt.ItemDataRole.UserRole:
            return a.id
        if role == Qt.ItemDataRole.ForegroundRole and index.column() == 4:
            return QColor(SCORE_COLORS[round(a.importance)])

    def sort(self, column, order=Qt.SortOrder.AscendingOrder):
        keys = [
            lambda a: a.start,
            lambda a: a.start,
            lambda a: a.end,
            lambda a: a.duration,
            lambda a: a.importance,
            lambda a: a.categories,
            lambda a: a.description,
            lambda a: a.status,
        ]
        self.set_items(
            sorted(self.items, key=keys[column], reverse=order == Qt.SortOrder.DescendingOrder)
        )


class AnnotationList(QTableView):
    selected = Signal(str)
    activated_annotation = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.table_model = AnnotationTableModel(self)
        self.setModel(self.table_model)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSortingEnabled(True)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.horizontalHeader().setStretchLastSection(True)
        self.clicked.connect(
            lambda index: self.selected.emit(self.table_model.items[index.row()].id)
        )
        self.doubleClicked.connect(
            lambda index: self.activated_annotation.emit(self.table_model.items[index.row()].id)
        )

    def set_items(self, items):
        header = self.horizontalHeader()
        self.table_model.set_items(items)
        self.table_model.sort(header.sortIndicatorSection(), header.sortIndicatorOrder())

    def select_id(self, identifier):
        for index, annotation in enumerate(self.table_model.items):
            if annotation.id == identifier:
                self.selectRow(index)
                return
