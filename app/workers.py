"""Background task helper.

Engines take seconds on a real scan; the UI thread must never run them. This
wraps ``QThreadPool`` so a page can write:

    run_task(lambda: carve_sulcus(...), on_done=self._show_result, on_error=self._fail)

Only the callback runs on the UI thread -- the callable itself must not touch
widgets.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal

from .utils.logger import get_logger

__all__ = ["run_task"]

log = get_logger("workers")

# QThreadPool deletes QRunnables; keep the signal object alive until it fires.
_alive: set = set()


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _Task(QRunnable):
    def __init__(self, fn: Callable[[], object]) -> None:
        super().__init__()
        self._fn = fn
        self.signals = _Signals()
        self.setAutoDelete(True)

    def run(self) -> None:
        try:
            result = self._fn()
        except Exception as exc:
            log.exception("background task failed")
            self.signals.failed.emit(f"{exc}")
        else:
            self.signals.done.emit(result)


def run_task(fn: Callable[[], object],
             on_done: Callable[[object], None],
             on_error: Callable[[str], None] | None = None) -> None:
    task = _Task(fn)
    _alive.add(task)

    # Queued on purpose: a plain lambda is not a QObject method, so an auto
    # connection would run it on the worker thread. Touching widgets from
    # there hangs or crashes; the docstring promise is that callbacks run on
    # the UI thread.
    task.signals.done.connect(on_done, Qt.QueuedConnection)
    if on_error is None:
        on_error = lambda msg: log.error("task error: %s", msg)  # noqa: E731
    task.signals.failed.connect(on_error, Qt.QueuedConnection)

    # drop the reference only after the UI-side slot has run
    task.signals.done.connect(lambda _r: _alive.discard(task), Qt.QueuedConnection)
    task.signals.failed.connect(lambda _m: _alive.discard(task), Qt.QueuedConnection)

    QThreadPool.globalInstance().start(task)
