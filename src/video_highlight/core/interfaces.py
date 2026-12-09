from threading import Event
from typing import Callable

Progress = Callable[[int, int], None]


class CancelledError(RuntimeError):
    """Raised at a safe boundary after cancellation was requested."""


def check_cancel(event: Event | None) -> None:
    if event is not None and event.is_set():
        raise CancelledError("Operation cancelled")
