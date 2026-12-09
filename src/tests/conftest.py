"""Shared fakes and fixtures: tests never touch the real screen, mouse or keyboard."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.calibration import Calibration, WindowInfo
from app.capture import Region
from app.config import load_settings
from app.safety import StopSignal
from app.solvers.base import SolverContext

IMAGES_DIR = Path(__file__).parent / "images"


class FakeCapture:
    """Returns the prepared frames in order and then repeats the last one."""

    def __init__(self, frames: Sequence[np.ndarray]) -> None:
        self.frames = list(frames)
        self.regions: list[Region] = []

    def grab(self, region: Region) -> np.ndarray:
        self.regions.append(region)
        return self.frames[min(len(self.regions), len(self.frames)) - 1]

    def close(self) -> None:
        pass


class FakeInput:
    """Records actions instead of sending them; obeys the stop signal like the real one."""

    def __init__(self, stop: StopSignal) -> None:
        self.stop = stop
        self.actions: list[tuple[Any, ...]] = []
        self.release_count = 0

    def click(self, x: int, y: int, button: str = "left") -> None:
        self.stop.check()
        self.actions.append(("click", x, y, button))

    def press(self, key: str) -> None:
        self.stop.check()
        self.actions.append(("press", key))

    def hold(self, key: str, seconds: float) -> None:
        self.stop.check()
        self.actions.append(("hold", key, seconds))

    def release_all(self) -> None:
        self.release_count += 1


def solid_frame(value: int, size: int = 32) -> np.ndarray:
    """Single-color BGR image."""
    return np.full((size, size, 3), value, dtype=np.uint8)


@pytest.fixture
def settings() -> dict[str, Any]:
    return load_settings()


@pytest.fixture
def calibration() -> Calibration:
    return Calibration(WindowInfo(hwnd=1, left=100, top=50, width=1920, height=1080), 1.0, 1.0)


@pytest.fixture
def make_context(
    settings: dict[str, Any], calibration: Calibration, tmp_path: Path
) -> Callable[..., SolverContext]:
    """Factory of contexts with fake capture/input; keyword args override solver settings."""

    def factory(
        frames: Sequence[np.ndarray], debug: dict[str, Any] | None = None, **solver_overrides: Any
    ) -> SolverContext:
        stop = StopSignal()
        debug_settings = {**settings["debug"], "output_dir": str(tmp_path / "debug"), **(debug or {})}
        return SolverContext(
            capture=FakeCapture(frames),
            input=FakeInput(stop),
            stop=stop,
            calibration=calibration,
            solver_settings={**settings["solver"], **solver_overrides},
            debug_settings=debug_settings,
        )

    return factory
