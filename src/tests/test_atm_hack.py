"""ATM hack: brightness-only vision on real captures and real-time simulations of the game."""

import logging
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from app.capture import Region, load_image
from app.config import load_puzzle_configs
from app.safety import StopSignal
from app.solvers.atm_hack import (
    AtmHackSolver,
    GridProbe,
    detect_grid,
    filled_fractions,
    filled_row,
    find_target_rows,
    header_shapes,
    mark_rows,
)
from app.solvers.base import Outcome, SolverContext
from app.vision import Box
from tests.conftest import IMAGES_DIR

FOLDER = IMAGES_DIR / "atm_hack"
# full-window captures named col<active>_row<highlight>_t<game timer>, codes N7 ON LL
CAPTURES = sorted(FOLDER.glob("col*.webp"))
NAME = re.compile(r"col(\d+)_row(\d+)_t([\d.]+)")
# frames recorded during real attempts, cropped to the puzzle region
RECORDED = {
    # attempt 1: N7 ON LL
    "rec_col1_row00.png": {"targets": [11, 0, 8], "filled": [11, 0, None], "active": 1, "marks": ()},
    "rec_col1_row05_mark03.png": {"targets": [11, 0, 8], "filled": [11, 5, None], "active": 1, "marks": (3,)},
    "rec_col1_mark01.png": {"targets": [11, 0, 8], "filled": [11, None, None], "active": 1, "marks": (1,)},
    # attempt 2: WD OO CH, highlight moving in zigzag
    "rec2_col0_row08.png": {"targets": [1, 6, 7], "filled": [8, None, None], "active": 0, "marks": ()},
}
COVERED = {
    "rec_denied.png": "ACCESO RECHAZADO after the 3rd miss",
    "rec2_covered.png": "Windows Alt+Tab switcher on top",
}
TARGET_ROWS = [11, 0, 8]  # N7, ON, LL
GAME_START_S = 80.0  # the game timer counts down from ~80 s
HIGHLIGHT_BGR = (0, 200, 255)
MARK_BGR = (40, 35, 115)
SEQUENTIAL = list(range(12))
ZIGZAG = [0, 11, 1, 10, 2, 9, 3, 8, 4, 7, 5, 6]


@pytest.fixture(scope="module")
def config() -> dict[str, Any]:
    return load_puzzle_configs()["atm_hack"]


def panel(path: Path, config: dict[str, Any]) -> np.ndarray:
    """The puzzle region, as the solver receives it (recorded frames are already cropped)."""
    image = load_image(path)
    r = config["region"]
    if image.shape[:2] == (r["height"], r["width"]):
        return image
    return image[r["y"] : r["y"] + r["height"], r["x"] : r["x"] + r["width"]]


def describe(path: Path) -> tuple[int, int, float]:
    """(active column, highlighted row, seconds since the puzzle opened) from the file name."""
    column, row, timer = NAME.search(path.stem).groups()
    return int(column), int(row), GAME_START_S - float(timer)


def expected(path: Path) -> dict[str, Any]:
    if path.name in RECORDED:
        return RECORDED[path.name]
    active, row, _ = describe(path)
    return {"targets": TARGET_ROWS, "filled": [row, None, None], "active": active, "marks": ()}


def visible_frames() -> list[Path]:
    return CAPTURES + [FOLDER / name for name in RECORDED]


def paint(frame: np.ndarray, cell: Box, bgr: tuple[int, int, int]) -> None:
    inner = cell.inset(3, 3)
    frame[inner.y : inner.y + inner.h, inner.x : inner.x + inner.w] = bgr


def test_there_are_captures() -> None:
    assert len(CAPTURES) == 9
    assert all((FOLDER / name).exists() for name in [*RECORDED, *COVERED])


@pytest.mark.parametrize("path", visible_frames(), ids=lambda p: p.stem)
def test_grid_is_found(path: Path, config) -> None:
    frame = panel(path, config)
    grid = detect_grid(frame, config["grid"], 1.0)
    assert grid.size == (3, 12)
    # columns start at x 728 / 893 / 1058 and rows at y ≈ 347 on screen (panel at 692, 223)
    for column, screen_x in zip(grid.columns, (728, 893, 1058)):
        assert abs(column[0].x - (screen_x - 692)) <= 3
        assert abs(column[0].y - (347 - 223)) <= 3
    assert GridProbe(grid, config, 1.0).intact(frame)


@pytest.mark.parametrize("name", COVERED, ids=list(COVERED.values()))
def test_covered_grid_is_detected(name: str, config) -> None:
    grid = detect_grid(panel(CAPTURES[0], config), config["grid"], 1.0)
    assert not GridProbe(grid, config, 1.0).intact(panel(FOLDER / name, config))


@pytest.mark.parametrize("path", visible_frames(), ids=lambda p: p.stem)
def test_target_rows(path: Path, config) -> None:
    frame = panel(path, config)
    grid = detect_grid(frame, config["grid"], 1.0)
    upscale = config["matching"]["upscale"]
    shapes = header_shapes(frame, config["header"], 1.0, (24, 72), grid.size[0], upscale)
    targets, _ = find_target_rows(frame, grid, shapes, config, 1.0)
    assert targets == expected(path)["targets"]


@pytest.mark.parametrize("path", visible_frames(), ids=lambda p: p.stem)
def test_filled_cells_and_marks(path: Path, config) -> None:
    frame = panel(path, config)
    grid = detect_grid(frame, config["grid"], 1.0)
    interiors = GridProbe(grid, config, 1.0).interiors(frame)
    want = expected(path)
    cells = config["cells"]
    assert [filled_row(f, cells) for f in filled_fractions(interiors, cells)] == want["filled"]
    assert mark_rows(interiors[want["active"]], cells) == want["marks"]


def test_colors_do_not_matter(config) -> None:
    """Swapping the color channels (another palette) changes nothing."""
    frame = panel(FOLDER / "rec_col1_row05_mark03.png", config)
    for order in ([2, 1, 0], [1, 2, 0]):
        solver = AtmHackSolver(config)
        state = solver.detect_state(np.ascontiguousarray(frame[:, :, order]))
        assert solver.targets == TARGET_ROWS
        assert state.filled == [11, 5, None] and state.marks == ()  # column 1 not active yet


def test_works_at_other_window_sizes(config) -> None:
    frame = panel(CAPTURES[0], config)
    small = cv2.resize(frame, None, fx=2 / 3, fy=2 / 3, interpolation=cv2.INTER_AREA)  # 1280×720
    solver = AtmHackSolver(config)
    state = solver.detect_state(small)
    assert solver.grid.size == (3, 12)
    assert solver.targets == TARGET_ROWS
    assert state.highlight == 0


def test_active_column_advances_after_a_few_frames(config) -> None:
    solver = AtmHackSolver(config)
    frame = panel(FOLDER / "rec_col1_row00.png", config)
    actives = []
    for i in range(config["progress"]["confirm_frames"]):
        solver.frame_time = i * 0.01
        actives.append(solver.detect_state(frame).active)
    assert actives == [0] * (len(actives) - 1) + [1]


def test_waits_for_the_puzzle_then_gives_up(config) -> None:
    solver = AtmHackSolver(config)
    black = np.zeros((630, 536, 3), np.uint8)
    solver.frame_time = 0.0
    state = solver.detect_state(black)
    assert not state.visible and solver.is_failed(state) is None and solver.solve(state) is None
    solver.frame_time = config["attempt"]["start_timeout_s"] + 0.1
    assert "not found" in solver.is_failed(solver.detect_state(black))


def test_ends_when_access_is_denied(config) -> None:
    solver = AtmHackSolver(config)
    solver.frame_time = 0.0
    assert solver.detect_state(panel(CAPTURES[0], config)).visible
    denied = panel(FOLDER / "rec_denied.png", config)
    for t in (0.1, 0.1 + config["attempt"]["lost_timeout_s"]):
        solver.frame_time = t
        state = solver.detect_state(denied)
    assert not state.visible
    assert "access denied" in solver.is_failed(state)


def test_follows_the_captures_in_time(config) -> None:
    """Nine frames 0.11 s apart: too few steps to trust the period, so no press yet."""
    solver = AtmHackSolver(config)
    for path in sorted(CAPTURES, key=lambda p: describe(p)[2]):
        _, row, seconds = describe(path)
        solver.frame_time = seconds
        state = solver.detect_state(panel(path, config))
        assert (state.active, state.target, state.highlight) == (0, 11, row)
    assert solver.solve(state) is None


class SimulatedGame:
    """The real puzzle image with synthetic highlights that move in real time.

    Acts as both the capture and the input. Each column has its own speed and order; a press
    that lands on the target locks the cell and starts the next column, a wrong one leaves a
    dim mark.
    """

    def __init__(
        self,
        config: dict[str, Any],
        speeds: list[float],
        orders: list[list[int]],
        latency_s: float,
        keys_reach_game: bool = True,
    ) -> None:
        by_row = {describe(p)[1]: p for p in CAPTURES}
        base, other = panel(by_row[2], config).copy(), panel(by_row[3], config)
        self.columns = detect_grid(base, config["grid"], 1.0).columns
        removed = self.columns[0][2]  # replace the real highlight with the same cell unhighlighted
        cell = np.s_[removed.y : removed.y + removed.h, removed.x : removed.x + removed.w]
        base[cell] = other[cell]
        self.base = base
        self.speeds = speeds
        self.orders = orders
        self.latency_s = latency_s
        self.keys_reach_game = keys_reach_game
        self.active = 0
        self.locked: list[int] = []
        self.marks: list[tuple[int, int, float]] = []  # (column, row, until)
        self.column_start = time.perf_counter()
        self.presses: list[tuple[int, int, float]] = []  # (column, row, how far into the step)

    def position(self, t: float) -> float:
        """Steps taken in the active column; each column starts 3 steps into its order."""
        return (t - self.column_start) * self.speeds[self.active] + 3

    def row_at(self, position: float) -> int:
        return self.orders[self.active][int(position) % 12]

    def grab(self, region: Region) -> np.ndarray:
        now = time.perf_counter()
        frame = self.base.copy()
        for column, row in enumerate(self.locked):
            paint(frame, self.columns[column][row], HIGHLIGHT_BGR)
        for column, row, until in self.marks:
            if now < until:
                paint(frame, self.columns[column][row], MARK_BGR)
        if self.active < len(self.speeds):
            paint(frame, self.columns[self.active][self.row_at(self.position(now))], HIGHLIGHT_BGR)
        return frame

    def close(self) -> None:
        pass

    def hold(self, key: str, seconds: float) -> None:
        landed = time.perf_counter() + self.latency_s
        position = self.position(landed)
        row = self.row_at(position)
        self.presses.append((self.active, row, position % 1))
        if not self.keys_reach_game:
            return
        if row == TARGET_ROWS[self.active]:
            self.locked.append(row)
            self.active += 1
            self.column_start = landed
        else:
            self.marks.append((self.active, row, landed + 0.4))

    def release_all(self) -> None:
        pass


def run_simulation(config, settings, calibration, game: SimulatedGame, timeout_s: float):
    context = SolverContext(
        capture=game,
        input=game,
        stop=StopSignal(),
        calibration=calibration,
        solver_settings=settings["solver"],
        debug_settings={**settings["debug"], "enabled": False},
    )
    return AtmHackSolver({**config, "timeout_s": timeout_s}, context).run()


@pytest.mark.parametrize(
    "speeds, orders",
    [
        ([9, 20, 35], [ZIGZAG, ZIGZAG, ZIGZAG]),
        ([9, 25, 45], [SEQUENTIAL, ZIGZAG, SEQUENTIAL]),
    ],
    ids=["zigzag-9-20-35", "mixed-9-25-45"],
)
def test_solves_the_whole_puzzle_in_real_time(config, settings, calibration, speeds, orders) -> None:
    game = SimulatedGame(config, speeds, orders, config["timing"]["latency_ms"] / 1000)
    result = run_simulation(config, settings, calibration, game, timeout_s=12.0)

    assert result.outcome is Outcome.SOLVED, result.summary()
    assert [(column, row) for column, row, _ in game.presses] == list(enumerate(TARGET_ROWS))
    for _, _, phase in game.presses:
        assert 0.15 < phase < 0.85  # aimed at the middle of the step
    assert result.mean_frame_ms < 50


def test_stops_before_the_lockout_when_keys_do_not_reach_the_game(
    config, settings, calibration, caplog
) -> None:
    game = SimulatedGame(
        config, [9, 20, 35], [ZIGZAG] * 3, config["timing"]["latency_ms"] / 1000, keys_reach_game=False
    )
    with caplog.at_level(logging.WARNING, logger="app.solvers.atm_hack"):
        result = run_simulation(config, settings, calibration, game, timeout_s=12.0)

    assert result.outcome is Outcome.FAILED
    assert "2 misses" in result.detail
    assert len(game.presses) == config["attempt"]["max_misses"]
    assert "may not have reached the game" in caplog.text
