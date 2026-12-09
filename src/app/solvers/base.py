"""Base class for solvers: capture → read state → decide → act → verify."""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar

import numpy as np
import pydirectinput

from app.calibration import Calibration
from app.capture import Region, ScreenCapture
from app.debug import DebugRecorder
from app.input import InputController, NotForegroundError
from app.safety import StopRequested, StopSignal

log = logging.getLogger(__name__)


class Outcome(Enum):
    SOLVED = "solved"
    FAILED = "failed"
    TIMEOUT = "timeout"
    STOPPED = "stopped"
    LOST_FOCUS = "lost focus"
    ERROR = "error"


@dataclass(frozen=True)
class SolverResult:
    outcome: Outcome
    detail: str
    frames: int
    elapsed_s: float
    mean_frame_ms: float

    @property
    def success(self) -> bool:
        return self.outcome is Outcome.SOLVED

    def summary(self) -> str:
        text = (
            f"{self.outcome.value} in {self.elapsed_s:.1f} s, {self.frames} frames, "
            f"{self.mean_frame_ms:.1f} ms/frame"
        )
        return f"{text} ({self.detail})" if self.detail else text


@dataclass
class SolverContext:
    """Everything a solver needs to act on the real game."""

    capture: ScreenCapture
    input: InputController
    stop: StopSignal
    calibration: Calibration
    solver_settings: dict[str, Any]
    debug_settings: dict[str, Any]


class BaseSolver(ABC):
    """A puzzle solver. Subclasses implement the four abstract methods.

    Without a context the solver only reads images, so detect_state(), is_solved()
    and solve() can be tested with saved captures without opening Roblox.
    """

    name: ClassVar[str] = ""  # matches config/puzzles/<name>.yaml

    def __init__(self, config: dict[str, Any], context: SolverContext | None = None) -> None:
        self.config = config
        self.context = context
        self.display_name: str = config.get("display_name", self.name)
        self.region: Region | None = None
        # perf_counter() time the current frame was captured (set by run(); tests set it by hand)
        self.frame_time: float = 0.0
        self._debug: DebugRecorder | None = None
        self._current: tuple[int, np.ndarray, Any] | None = None  # (index, frame, state)
        if context is not None:
            self.region = context.calibration.region_to_screen(Region.from_config(config["region"]))

    # ---- to implement in each puzzle ----

    @abstractmethod
    def detect_state(self, frame: np.ndarray) -> Any:
        """Read the puzzle state from a BGR capture of its region."""

    @abstractmethod
    def is_solved(self, state: Any) -> bool:
        """True if the state shows the puzzle as solved."""

    @abstractmethod
    def solve(self, state: Any) -> Any | None:
        """Decide the next action; None means wait for the next frame."""

    @abstractmethod
    def execute(self, action: Any) -> None:
        """Perform the action with click()/press()/hold()."""

    def is_failed(self, state: Any) -> str | None:
        """Optional: reason why the attempt can no longer succeed (e.g. the puzzle closed)."""
        return None

    def draw_debug(self, frame: np.ndarray, state: Any) -> np.ndarray | None:
        """Optional: image with what the solver detected drawn on top (debug mode)."""
        return None

    # ---- helpers for execute(); coordinates relative to the captured region ----

    def click(self, x: int, y: int, button: str = "left") -> None:
        ctx = self._require_context()
        ctx.input.click(self.region.left + x, self.region.top + y, button)

    def press(self, key: str) -> None:
        self._require_context().input.press(key)

    def hold(self, key: str, seconds: float) -> None:
        self._require_context().input.hold(key, seconds)

    def snapshot(self, tag: str) -> None:
        """In debug mode, save the current frame (raw and annotated) right now."""
        if self._debug is None or not self._debug.enabled or self._current is None:
            return
        index, frame, state = self._current
        # during detect_state() there is no state yet: save the raw frame only
        annotate = (lambda: self.draw_debug(frame, state)) if state is not None else (lambda: None)
        self._debug.snapshot(index, frame, annotate, tag)

    # ---- main loop ----

    def run(self) -> SolverResult:
        """Run attempts until solved, timeout or stop. Always releases the input on exit.

        The caller resets the stop signal when the user activates the solver.
        """
        ctx = self._require_context()
        timeout_s = float(self.config.get("timeout_s", ctx.solver_settings["timeout_s"]))
        frame_interval_s = 1.0 / float(self.config.get("max_fps", ctx.solver_settings["max_fps"]))
        debug = DebugRecorder(ctx.debug_settings, self.name)
        self._debug = debug
        debug.attach_log()
        if debug.enabled:
            log.info("Debug output in %s", debug.directory)

        start = time.perf_counter()
        frames = 0
        busy_ms = 0.0
        outcome, detail = Outcome.ERROR, ""
        try:
            while True:
                ctx.stop.check()
                frame_start = time.perf_counter()
                if frame_start - start > timeout_s:
                    outcome = Outcome.TIMEOUT
                    break

                frame = ctx.capture.grab(self.region)
                grabbed = time.perf_counter()
                # the frame shows the screen somewhere during the grab: take the midpoint
                self.frame_time = (frame_start + grabbed) / 2
                self._current = (frames, frame, None)
                state = self.detect_state(frame)
                self._current = (frames, frame, state)
                solved = self.is_solved(state)
                failure = None if solved else self.is_failed(state)
                action = None if solved or failure else self.solve(state)
                frame_ms = (time.perf_counter() - frame_start) * 1000
                busy_ms += frame_ms
                debug.record(
                    frames, frame_start - start, (grabbed - frame_start) * 1000, frame_ms,
                    frame, state, action,
                    lambda frame=frame, state=state: self.draw_debug(frame, state),
                )
                frames += 1

                if solved:
                    outcome = Outcome.SOLVED
                    break
                if failure:
                    outcome, detail = Outcome.FAILED, failure
                    break
                if action is not None:
                    self.execute(action)
                ctx.stop.sleep_until(frame_start + frame_interval_s)
        except StopRequested:
            outcome = Outcome.STOPPED
        except pydirectinput.FailSafeException:
            outcome, detail = Outcome.STOPPED, "fail-safe: mouse in the corner"
        except NotForegroundError as error:
            outcome, detail = Outcome.LOST_FOCUS, str(error)
        except Exception as error:
            log.exception("Error in solver %s", self.name)
            outcome, detail = Outcome.ERROR, f"{type(error).__name__}: {error}"
        finally:
            ctx.input.release_all()

        result = SolverResult(
            outcome, detail, frames, time.perf_counter() - start, busy_ms / frames if frames else 0.0
        )
        debug.finish(result.summary())
        return result

    def _require_context(self) -> SolverContext:
        if self.context is None:
            raise RuntimeError(f"{type(self).__name__} has no context: it can only read images")
        return self.context
