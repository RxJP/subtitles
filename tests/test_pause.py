"""Tests for cooperative signal handling."""

from __future__ import annotations

import os
import signal

import pytest

from subtitles.pause import NeverPause, PauseController


def test_never_pause_is_never_requested() -> None:
    assert NeverPause().requested is False


def test_first_signal_pauses_and_second_interrupts() -> None:
    controller = PauseController()
    with controller:
        assert controller.requested is False
        os.kill(os.getpid(), signal.SIGINT)
        assert controller.requested is True
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGINT)
    # Handler must be uninstalled after leaving the context.
    assert signal.getsignal(signal.SIGINT) is not controller._handle_signal
    assert signal.getsignal(signal.SIGTERM) is not controller._handle_signal


def test_manual_pause_request() -> None:
    controller = PauseController()
    controller.request_pause()
    assert controller.requested is True
