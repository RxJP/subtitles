"""Cooperative pause handling for SIGINT/SIGTERM."""

from __future__ import annotations

import signal
from types import FrameType
from typing import Protocol, Self


class PauseSignal(Protocol):
    """Anything the pipeline can poll to learn whether a pause was requested."""

    @property
    def requested(self) -> bool: ...


class NeverPause:
    """Default pause signal for library callers."""

    @property
    def requested(self) -> bool:
        return False


class PauseController:
    """Turn SIGINT/SIGTERM into a graceful pause request.

    The first signal only sets a flag. The pipeline checks the flag between
    Whisper segments, checkpoints the completed work, and exits cleanly. A
    second signal raises ``KeyboardInterrupt`` to force an immediate stop.
    """

    def __init__(self) -> None:
        self._requested = False
        self._previous_handlers: dict[int, signal.Handlers] = {}
        self._installed = False

    @property
    def requested(self) -> bool:
        return self._requested

    def request_pause(self) -> None:
        """Request a pause (used by signal handlers and tests)."""
        self._requested = True

    def _handle_signal(self, signum: int, frame: FrameType | None) -> None:
        if self._requested:
            raise KeyboardInterrupt
        self._requested = True

    def install(self) -> None:
        if self._installed:
            return
        for signum in (signal.SIGINT, signal.SIGTERM):
            self._previous_handlers[int(signum)] = signal.getsignal(signum)
            signal.signal(signum, self._handle_signal)
        self._installed = True

    def restore(self) -> None:
        if not self._installed:
            return
        for signum, handler in self._previous_handlers.items():
            signal.signal(signum, handler)
        self._previous_handlers.clear()
        self._installed = False

    def __enter__(self) -> Self:
        self.install()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.restore()
