"""Runs one solver at a time in a worker thread, independent of the UI."""

import logging
import threading
from collections.abc import Callable
from typing import Any, NamedTuple

from app.calibration import (
    Calibration,
    WindowNotFoundError,
    calibrate,
    focus_window,
    is_foreground,
    is_on_primary_monitor,
)
from app.capture import ScreenCapture
from app.config import load_puzzle_configs
from app.input import InputController
from app.safety import StopSignal
from app.solvers import discover
from app.solvers.base import SolverContext, SolverResult

log = logging.getLogger(__name__)

# panel section for puzzles whose config has no `category`
DEFAULT_CATEGORY = "Heists"


class SolverEntry(NamedTuple):
    name: str
    display_name: str
    category: str  # panel section the solver is listed under


class SolverRunner:
    """Starts solvers on demand and stops them immediately when asked.

    Callbacks may be called from the worker thread; the UI must forward them to its own thread.
    """

    def __init__(
        self,
        settings: dict[str, Any],
        stop: StopSignal,
        on_status: Callable[[str], None],
        on_finished: Callable[[str, SolverResult], None],
    ) -> None:
        self._settings = settings
        self._stop = stop
        self._on_status = on_status
        self._on_finished = on_finished
        self._capture = ScreenCapture()
        self._input = InputController(settings["input"], stop)
        self._puzzles = load_puzzle_configs()
        self._solvers = discover()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

        for name in self._solvers.keys() - self._puzzles.keys():
            log.warning("Solver %r has no config/puzzles/%s.yaml; it will not be shown", name, name)
        for name in self._puzzles.keys() - self._solvers.keys():
            log.warning("config/puzzles/%s.yaml has no registered solver", name)

    def available_names(self) -> set[str]:
        """Solvers that have both a registered class and a config."""
        return self._solvers.keys() & self._puzzles.keys()

    def available(self) -> list[SolverEntry]:
        """The available solvers, sorted by category and then by name."""
        entries = [
            SolverEntry(
                name,
                self._puzzles[name].get("display_name", name),
                self._puzzles[name].get("category", DEFAULT_CATEGORY),
            )
            for name in self.available_names()
        ]
        return sorted(entries, key=lambda e: (e.category, e.name))

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def calibrate(self) -> Calibration:
        """Find the Roblox window; raises WindowNotFoundError if it is not there."""
        calibration = calibrate(self._settings["window"])
        if not is_on_primary_monitor(calibration.window):
            self._on_status("Warning: Roblox is not fully on the primary monitor; clicks may miss")
        return calibration

    def start(self, name: str) -> bool:
        """Start the solver in the background; False if another one is running or it does not exist."""
        with self._lock:
            if self.busy:
                self._on_status("A solver is already running")
                return False
            if name not in self.available_names():
                self._on_status(f"Unknown solver: {name}")
                return False
            # The user just activated a solver: clear any previous stop
            self._stop.reset()
            self._thread = threading.Thread(
                target=self._run, args=(name,), name=f"solver-{name}", daemon=True
            )
            self._thread.start()
            return True

    def stop(self) -> None:
        """Immediate stop, safe to call from any thread (including the pynput one)."""
        self._stop.trigger()
        self._input.release_all()

    def _run(self, name: str) -> None:
        try:
            calibration = self.calibrate()
            hwnd = calibration.window.hwnd
            focused = focus_window(hwnd, self._settings["solver"]["focus_delay_s"])
            if not focused and self._settings["input"]["require_foreground"]:
                self._on_status("Could not bring Roblox to the front; click the game and try again")
                return
            self._input.set_foreground_check(lambda: is_foreground(hwnd))

            context = SolverContext(
                capture=self._capture,
                input=self._input,
                stop=self._stop,
                calibration=calibration,
                solver_settings=self._settings["solver"],
                debug_settings=self._settings["debug"],
            )
            solver = self._solvers[name](self._puzzles[name], context)
            self._on_status(f"Running {solver.display_name}…")
            result = solver.run()
            log.info("%s: %s", name, result.summary())
            self._on_finished(name, result)
        except WindowNotFoundError as error:
            self._on_status(str(error))
        except Exception as error:
            log.exception("Could not start solver %s", name)
            self._on_status(f"Error: {error}")
        finally:
            self._capture.close()
