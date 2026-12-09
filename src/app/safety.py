"""Global stop signal: the panic key sets it and everything else obeys it."""

import threading
import time

# Event.wait is only as precise as the system timer (up to ~15 ms on Windows); the last
# stretch of a precise sleep uses time.sleep, which is high resolution since Python 3.11.
_COARSE_MARGIN_S = 0.02
_FINE_SLICE_S = 0.001


class StopRequested(Exception):
    """An immediate stop was requested (panic key or Stop button)."""


class StopSignal:
    """Flag shared across threads to cut any action in progress."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def trigger(self) -> None:
        self._event.set()

    def reset(self) -> None:
        self._event.clear()

    def is_set(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        """Raise StopRequested if a stop was requested."""
        if self._event.is_set():
            raise StopRequested

    def wait(self, seconds: float) -> None:
        """Sleep `seconds`, but wake up and raise StopRequested if a stop is requested."""
        if seconds <= 0:
            self.check()
        elif self._event.wait(seconds):
            raise StopRequested

    def sleep_until(self, deadline: float) -> None:
        """Sleep until time.perf_counter() reaches `deadline` (~1 ms precision); stoppable."""
        while True:
            self.check()
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return
            if remaining > _COARSE_MARGIN_S:
                if self._event.wait(remaining - _COARSE_MARGIN_S):
                    raise StopRequested
            else:
                time.sleep(min(remaining, _FINE_SLICE_S))
