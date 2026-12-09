"""The base loop: solve, timeout, stop, errors and debug dumps, with a toy solver."""

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.calibration import Calibration, WindowInfo
from app.capture import Region
from app.config import resolve_path
from app.input import NotForegroundError
from app.solvers.base import BaseSolver, Outcome
from tests.conftest import solid_frame

DARK, LIGHT = solid_frame(10), solid_frame(250)

CONFIG = {
    "display_name": "Brightness",
    "region": {"x": 10, "y": 20, "width": 32, "height": 32},
    "max_fps": 1000,
    "thresholds": {"solved_brightness": 200},
    "click_point": [5, 6],
}


class BrightnessSolver(BaseSolver):
    """Toy puzzle: click until the region turns light."""

    name = "brightness"

    def detect_state(self, frame: np.ndarray) -> int:
        return int(frame.mean())

    def is_solved(self, state: int) -> bool:
        return state >= self.config["thresholds"]["solved_brightness"]

    def solve(self, state: int) -> tuple[int, int]:
        return tuple(self.config["click_point"])

    def execute(self, action: tuple[int, int]) -> None:
        self.click(*action)

    def draw_debug(self, frame: np.ndarray, state: Any) -> np.ndarray:
        return 255 - frame


def test_reads_images_without_context() -> None:
    solver = BrightnessSolver(CONFIG)
    assert solver.is_solved(solver.detect_state(LIGHT))
    assert not solver.is_solved(solver.detect_state(DARK))
    with pytest.raises(RuntimeError):
        solver.click(0, 0)


def test_solves_and_clicks_in_screen_coordinates(make_context) -> None:
    context = make_context([DARK, DARK, LIGHT])
    result = BrightnessSolver(CONFIG, context).run()

    assert result.outcome is Outcome.SOLVED and result.success
    assert result.frames == 3
    # window (100, 50) + region (10, 20) + point in the region (5, 6)
    assert context.input.actions == [("click", 115, 76, "left")] * 2
    assert context.capture.regions[0] == Region(110, 70, 32, 32)
    assert context.input.release_count == 1


def test_region_follows_calibration_scale(make_context) -> None:
    context = make_context([LIGHT])
    context.calibration = Calibration(WindowInfo(1, 0, 0, 960, 540), 0.5, 0.5)
    assert BrightnessSolver(CONFIG, context).region == Region(5, 10, 16, 16)


def test_times_out(make_context) -> None:
    context = make_context([DARK], timeout_s=0.05)
    result = BrightnessSolver(CONFIG, context).run()
    assert result.outcome is Outcome.TIMEOUT
    assert context.input.release_count == 1


def test_config_overrides_timeout(make_context) -> None:
    context = make_context([DARK], timeout_s=60.0)
    result = BrightnessSolver({**CONFIG, "timeout_s": 0.05}, context).run()
    assert result.outcome is Outcome.TIMEOUT


def test_stop_interrupts_and_releases(make_context) -> None:
    class StoppingSolver(BrightnessSolver):
        def execute(self, action: tuple[int, int]) -> None:
            super().execute(action)
            self.context.stop.trigger()  # as if F12 were pressed right after the first click

    context = make_context([DARK])
    result = StoppingSolver(CONFIG, context).run()
    assert result.outcome is Outcome.STOPPED
    assert len(context.input.actions) == 1
    assert context.input.release_count == 1


def test_failure_ends_the_attempt(make_context) -> None:
    class ClosingSolver(BrightnessSolver):
        def is_failed(self, state: int) -> str | None:
            return "puzzle closed" if state < 50 else None

    context = make_context([DARK])
    result = ClosingSolver(CONFIG, context).run()
    assert result.outcome is Outcome.FAILED and result.detail == "puzzle closed"
    assert context.input.actions == []


def test_frame_time_is_set_during_the_grab(make_context) -> None:
    context = make_context([LIGHT])
    solver = BrightnessSolver(CONFIG, context)
    before = time.perf_counter()
    solver.run()
    assert before <= solver.frame_time <= time.perf_counter()


def test_lost_focus(make_context) -> None:
    class UnfocusedSolver(BrightnessSolver):
        def execute(self, action: tuple[int, int]) -> None:
            raise NotForegroundError("Roblox is not the active window")

    result = UnfocusedSolver(CONFIG, make_context([DARK])).run()
    assert result.outcome is Outcome.LOST_FOCUS


def test_error_is_reported_and_input_released(make_context) -> None:
    class BrokenSolver(BrightnessSolver):
        def detect_state(self, frame: np.ndarray) -> int:
            raise ValueError("unexpected frame")

    context = make_context([DARK])
    result = BrokenSolver(CONFIG, context).run()
    assert result.outcome is Outcome.ERROR
    assert "ValueError" in result.detail
    assert context.input.release_count == 1


def test_debug_saves_frames_log_and_result(make_context) -> None:
    context = make_context(
        [DARK, DARK, DARK, LIGHT],
        debug={"enabled": True, "save_every_n_frames": 2, "buffer_frames": 3},
    )
    BrightnessSolver(CONFIG, context).run()

    (run_dir,) = (p for p in _debug_root(context).iterdir() if p.is_dir())
    # live: every 2 frames (0 and 2), raw and annotated
    assert sorted(p.name for p in run_dir.glob("*.png")) == [
        "00000_frame.png", "00000_seen.png", "00002_frame.png", "00002_seen.png",
    ]
    # black box: the last 3 frames
    assert sorted(p.name for p in (run_dir / "last_frames").glob("*_frame.png")) == [
        "00001_frame.png", "00002_frame.png", "00003_frame.png",
    ]
    log_lines = (run_dir / "log.tsv").read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == 1 + 4
    assert (run_dir / "result.txt").read_text(encoding="utf-8").startswith("solved")


def test_debug_keeps_the_attempts_log_messages_and_snapshots(make_context) -> None:
    class TalkingSolver(BrightnessSolver):
        def execute(self, action: tuple[int, int]) -> None:
            super().execute(action)
            logging.getLogger("app.solvers.talking").debug("clicked %s", action)
            self.snapshot("click")

    context = make_context([DARK, LIGHT], debug={"enabled": True})
    TalkingSolver(CONFIG, context).run()

    (run_dir,) = (p for p in _debug_root(context).iterdir() if p.is_dir())
    assert "clicked (5, 6)" in (run_dir / "events.log").read_text(encoding="utf-8")
    assert (run_dir / "00000_click_frame.png").exists()
    assert (run_dir / "00000_click_seen.png").exists()
    # the handler is removed afterwards
    assert not any(
        getattr(h, "baseFilename", "").startswith(str(run_dir))
        for h in logging.getLogger("app").handlers
    )


def test_snapshot_before_the_state_exists(make_context) -> None:
    """A snapshot taken inside detect_state() saves the raw frame and does not break the run."""

    class EarlySnapshotSolver(BrightnessSolver):
        def detect_state(self, frame: np.ndarray) -> int:
            self.snapshot("early")
            return super().detect_state(frame)

    context = make_context([LIGHT], debug={"enabled": True})
    result = EarlySnapshotSolver(CONFIG, context).run()
    assert result.outcome is Outcome.SOLVED
    (run_dir,) = (p for p in _debug_root(context).iterdir() if p.is_dir())
    assert (run_dir / "00000_early_frame.png").exists()
    assert not (run_dir / "00000_early_seen.png").exists()


def test_debug_disabled_writes_nothing(make_context) -> None:
    context = make_context([LIGHT], debug={"enabled": False})
    BrightnessSolver(CONFIG, context).run()
    assert not _debug_root(context).exists()


def _debug_root(context) -> Path:
    return resolve_path(context.debug_settings["output_dir"])
