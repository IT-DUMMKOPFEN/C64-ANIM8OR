"""Run slow work (import, conversion, fitting) in a background thread."""

from __future__ import annotations

import traceback
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(float)


class Task(QRunnable):
    """Calls fn(*args, **kwargs) in the thread pool.

    If `with_progress` is set, fn gets a keyword argument progress=callable(float).
    The signals are delivered in the GUI thread.
    """

    def __init__(self, fn: Callable[..., Any], *args, with_progress: bool = False, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = _Signals()
        if with_progress:
            self.kwargs["progress"] = self.signals.progress.emit
        self.setAutoDelete(False)

    def run(self) -> None:  # executed in a worker thread
        try:
            result = self.fn(*self.args, **self.kwargs)
        except Exception as e:  # noqa: BLE001 - shown to the user
            name = type(e).__name__
            msg = str(e) or name
            if name not in ("ImportError_", "ImportCancelled", "ExportError"):
                msg = f"{msg}\n\n{traceback.format_exc(limit=3)}"
            self.signals.failed.emit(msg if name != "ImportCancelled" else "")
        else:
            self.signals.done.emit(result)


class _Relay(QObject):
    """Lives in the GUI thread. Connecting the worker signals to the bound slots of
    a QObject makes Qt deliver them as queued calls in the GUI thread."""

    def __init__(self, runner: "TaskRunner", task: Task, on_done, on_failed, on_progress):
        super().__init__(runner)
        self.runner, self.task = runner, task
        self.on_done, self.on_failed, self.on_progress = on_done, on_failed, on_progress

    @Slot(object)
    def done(self, result) -> None:
        self.runner._finish(self)
        self.on_done(result)

    @Slot(str)
    def failed(self, msg: str) -> None:
        self.runner._finish(self)
        if self.on_failed:
            self.on_failed(msg)

    @Slot(float)
    def progress(self, value: float) -> None:
        if self.on_progress:
            self.on_progress(value)


class TaskRunner(QObject):
    """Starts tasks and keeps them alive until they report back."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = QThreadPool.globalInstance()
        self._relays: set[_Relay] = set()

    def start(self, task: Task, on_done: Callable[[Any], None],
              on_failed: Callable[[str], None] | None = None,
              on_progress: Callable[[float], None] | None = None) -> Task:
        relay = _Relay(self, task, on_done, on_failed, on_progress)
        self._relays.add(relay)
        task.signals.done.connect(relay.done)
        task.signals.failed.connect(relay.failed)
        task.signals.progress.connect(relay.progress)
        self.pool.start(task)
        return task

    def _finish(self, relay: _Relay) -> None:
        self._relays.discard(relay)
        relay.deleteLater()

    def busy(self) -> bool:
        return bool(self._relays)

    def wait(self, msecs: int = 3000) -> None:
        self.pool.waitForDone(msecs)
