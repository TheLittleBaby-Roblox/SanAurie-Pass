"""StopSignal."""

import threading
import time

import pytest

from app.safety import StopRequested, StopSignal


def test_check_and_reset() -> None:
    stop = StopSignal()
    stop.check()
    stop.trigger()
    with pytest.raises(StopRequested):
        stop.check()
    stop.reset()
    stop.check()


def test_wait_wakes_up_on_trigger() -> None:
    stop = StopSignal()
    threading.Timer(0.05, stop.trigger).start()
    start = time.perf_counter()
    with pytest.raises(StopRequested):
        stop.wait(5.0)
    assert time.perf_counter() - start < 1.0


def test_sleep_until_is_precise() -> None:
    stop = StopSignal()
    for delay in (0.003, 0.012, 0.04):
        deadline = time.perf_counter() + delay
        stop.sleep_until(deadline)
        assert 0 <= time.perf_counter() - deadline < 0.003


def test_sleep_until_stops() -> None:
    stop = StopSignal()
    threading.Timer(0.05, stop.trigger).start()
    start = time.perf_counter()
    with pytest.raises(StopRequested):
        stop.sleep_until(start + 5.0)
    assert time.perf_counter() - start < 1.0


def test_wait_with_no_time_left_only_checks() -> None:
    stop = StopSignal()
    stop.wait(-0.01)
    stop.trigger()
    with pytest.raises(StopRequested):
        stop.wait(0)
