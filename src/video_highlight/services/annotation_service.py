"""Qt-independent editing commands, history, coverage and training-safe fill."""

from datetime import datetime, timezone
from uuid import uuid4

from video_highlight.core.entities import SegmentAnnotation
from video_highlight.datasets.annotation_document import AnnotationDocument, uncovered, union_ranges


class AnnotationService:
    """One history entry per committed edit, including a completed mouse drag."""

    def __init__(self, document: AnnotationDocument):
        self.document = document
        self.undo_stack: list[dict] = []
        self.redo_stack: list[dict] = []
        self.revision = 0

    def _content(self) -> dict:
        # Commands replace values rather than mutating saved annotation objects in place.
        # Structural sharing keeps 200 edits of a long recording from copying every string.
        return {name: getattr(self.document, name) for name in AnnotationDocument.model_fields}

    def commit(self, **updates) -> None:
        before = {name: getattr(self.document, name) for name in updates}
        payload = self._content() | updates
        candidate = AnnotationDocument.model_validate(payload)
        self.undo_stack.append(before)
        self.undo_stack = self.undo_stack[-200:]
        self.redo_stack.clear()
        self.document = candidate
        self.revision += 1

    def put(self, annotation: SegmentAnnotation) -> None:
        value = annotation.model_dump()
        value["updated_at"] = datetime.now(timezone.utc)
        candidate = SegmentAnnotation.model_validate(value)
        items = [a for a in self.document.annotations if a.id != candidate.id]
        self.commit(annotations=sorted([*items, candidate], key=lambda a: a.start))

    def delete(self, identifier: str) -> None:
        self.commit(annotations=[a for a in self.document.annotations if a.id != identifier])

    def copy(self, identifier: str) -> SegmentAnnotation:
        original = next(a for a in self.document.annotations if a.id == identifier)
        value = original.model_dump() | {
            "id": str(uuid4()),
            "created_at": datetime.now(timezone.utc),
        }
        duplicate = SegmentAnnotation.model_validate(value)
        self.put(duplicate)
        return duplicate

    def undo(self) -> bool:
        return self._restore(self.undo_stack, self.redo_stack)

    def redo(self) -> bool:
        return self._restore(self.redo_stack, self.undo_stack)

    def _restore(self, source: list[dict], destination: list[dict]) -> bool:
        if not source:
            return False
        patch = source.pop()
        destination.append({name: getattr(self.document, name) for name in patch})
        self.document = AnnotationDocument.model_validate(self._content() | patch)
        self.revision += 1
        return True

    def mark_reviewed(self, start: float, end: float) -> None:
        if not 0 <= start < end <= self.document.duration:
            raise ValueError("Некорректный просмотренный диапазон")
        ranges = union_ranges(
            [(r.start, r.end) for r in self.document.reviewed_ranges] + [(start, end)]
        )
        self.commit(reviewed_ranges=[{"start": a, "end": b} for a, b in ranges])

    def fill_preview(self, start: float, end: float) -> list[tuple[float, float]]:
        if start < 0 or end <= start or end > self.document.duration:
            raise ValueError("Некорректный диапазон заполнения")
        if uncovered(start, end, [(r.start, r.end) for r in self.document.reviewed_ranges]):
            raise ValueError("Сначала явно отметьте весь выбранный диапазон просмотренным")
        return uncovered(start, end, [(a.start, a.end) for a in self.document.annotations])

    def fill(self, start: float, end: float, importance: int) -> None:
        if importance not in (0, 1):
            raise ValueError("Оценка заполнения должна быть 0 или 1")
        items = [
            SegmentAnnotation(start=a, end=b, importance=importance)
            for a, b in self.fill_preview(start, end)
        ]
        self.commit(annotations=sorted([*self.document.annotations, *items], key=lambda a: a.start))

    def statistics(self) -> dict:
        items = [a for a in self.document.annotations if a.status == "confirmed"]
        labelled = sum(b - a for a, b in union_ranges([(a.start, a.end) for a in items]))
        reviewed = sum(
            b - a
            for a, b in union_ranges([(a.start, a.end) for a in self.document.reviewed_ranges])
        )
        return {
            "videos": 1,
            "duration": self.document.duration,
            "reviewed_seconds": reviewed,
            "labelled_seconds": labelled,
            "coverage_percent": labelled / self.document.duration * 100,
            "score_counts": {str(i): sum(a.importance == i for a in items) for i in range(5)},
            "score_seconds": {
                str(i): sum(
                    b - a
                    for a, b in union_ranges([(a.start, a.end) for a in items if a.importance == i])
                )
                for i in range(5)
            },
            "categories": {
                c: sum(c in a.categories for a in items) for c in self.document.categories
            },
        }
