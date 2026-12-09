"""ATM hack ("circuit"): press Space when the moving highlight reaches each column's code.

The header shows one target code per column. A highlight moves through the active column in
a loop, faster on every column, following an order that changes between attempts (top to
bottom, zigzag from the ends to the middle, ...); a right press locks that cell and the next
column starts, the third wrong press locks you out ("ACCESO RECHAZADO").

Everything is judged on brightness only, because the puzzle's colors change between attempts:
- the grid comes from the bright cell borders, the target rows from the shapes of the text;
- a filled (bright) cell is either the moving highlight or a locked, finished code;
- the active column is the rightmost one with a filled cell, and it only moves forward;
- the order and the step period of each column are learned before pressing (PatternTracker);
- when the borders disappear, something covers the grid or the puzzle closed: the attempt ended.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from app.solvers import register
from app.solvers.base import BaseSolver, SolverContext
from app.timing import PatternTracker
from app.vision import (
    Box,
    brightness,
    group_positions,
    normalize_shape,
    runs,
    shape_iou,
    split_at_widest_gaps,
    text_mask,
)

log = logging.getLogger(__name__)

# BGR colors for the debug image only
_GREY, _GREEN, _WHITE = (90, 90, 90), (0, 255, 0), (255, 255, 255)
_RED, _YELLOW = (0, 0, 255), (0, 255, 255)


class GridNotFoundError(RuntimeError):
    """The code grid could not be located in the frame."""


@dataclass(frozen=True)
class Grid:
    columns: list[list[Box]]  # columns[c][r]

    @property
    def size(self) -> tuple[int, int]:
        """(columns, rows)."""
        return len(self.columns), len(self.columns[0])


@dataclass
class AtmState:
    time: float
    visible: bool
    filled: list[int | None] = field(default_factory=list)  # filled row of each column
    active: int | None = None
    target: int | None = None  # target row in the active column
    highlight: int | None = None
    marks: tuple[int, ...] = ()  # wrong-press marks in the active column
    rate: float | None = None  # rows per second of the highlight

    def __repr__(self) -> str:
        filled = ",".join("-" if f is None else str(f) for f in self.filled) or "-"
        rate = f"{self.rate:.1f}" if self.rate else "-"
        return (
            f"t={self.time:.3f} visible={self.visible} filled=[{filled}] active={self.active} "
            f"target={self.target} highlight={self.highlight} marks={list(self.marks)} rate={rate}"
        )


@dataclass(frozen=True)
class Press:
    at: float  # perf_counter() time to press
    column: int
    row: int


# ---- vision (pure functions, tested with the captures in src/tests/images/atm_hack/) ----


def detect_grid(frame: np.ndarray, cfg: dict[str, Any], scale: float) -> Grid:
    """Find columns from their vertical borders and rows from the runs along a left border."""
    area = Box.from_config(cfg["area"], scale)
    border = brightness(area.crop(frame)) >= cfg["border_min"]

    vertical = np.flatnonzero(border.mean(axis=0) >= cfg["line_fraction"])
    lines = group_positions(vertical, max(1, round(cfg["line_max_gap"] * scale)))
    if len(lines) < 2 or len(lines) % 2:
        raise GridNotFoundError(f"found {len(lines)} vertical borders, expected an even number")
    pairs = list(zip(lines[0::2], lines[1::2]))

    # rows are shared by every column; take them from the clearest one
    min_height = max(1, round(cfg["min_cell_height"] * scale))
    candidates = [runs(border[:, left[0] : left[1] + 1].any(axis=1), min_height) for left, _ in pairs]
    regular = [rows for rows in candidates if _evenly_spaced(rows, cfg["pitch_tolerance"])]
    if not regular:
        raise GridNotFoundError("no column has evenly spaced rows")
    rows = max(regular, key=len)

    return Grid(
        [
            [Box(area.x + left[0], area.y + y0, right[1] - left[0] + 1, y1 - y0) for y0, y1 in rows]
            for left, right in pairs
        ]
    )


def _evenly_spaced(rows: list[tuple[int, int]], tolerance: float) -> bool:
    if len(rows) < 2:
        return False
    pitch = np.diff([start for start, _ in rows])
    median = np.median(pitch)
    return bool(np.all(np.abs(pitch - median) <= tolerance * median))


class GridProbe:
    """Reads every cell interior and border of a grid in one vectorized pass.

    The pixel positions are computed once per grid; each frame then costs a single gather
    instead of dozens of small crops.
    """

    def __init__(self, grid: Grid, config: dict[str, Any], scale: float) -> None:
        self.size = grid.size
        self._grid_cfg = config["grid"]
        cells = [cell for column in grid.columns for cell in column]
        inset = round(config["cells"]["inset"] * scale)
        interiors = [cell.inset(inset, inset) for cell in cells]
        h, w = min(b.h for b in interiors), min(b.w for b in interiors)
        self._ys = np.stack([np.arange(b.y, b.y + h) for b in interiors])[:, :, None]
        self._xs = np.stack([np.arange(b.x, b.x + w) for b in interiors])[:, None, :]
        # border lines, 2 px wide, away from the rounded corners
        corner = round(self._grid_cfg["border_corner"] * scale)
        bh = max(1, min(c.h for c in cells) - 2 * corner)
        self._border_ys = np.stack([np.arange(c.y + corner, c.y + corner + bh) for c in cells])[:, :, None]
        self._border_xs = np.stack(
            [[c.x, c.x + 1, c.x + c.w - 2, c.x + c.w - 1] for c in cells]
        )[:, None, :]

    def interiors(self, frame: np.ndarray) -> np.ndarray:
        """Brightness of every cell interior: (columns, rows, height, width)."""
        values = brightness(frame[self._ys, self._xs])
        return values.reshape(*self.size, *values.shape[1:])

    def intact(self, frame: np.ndarray) -> bool:
        """False when something covers the grid (end message) or the puzzle closed.

        Counts the cells whose left and right borders are both visible: all of them normally,
        about half or less under the "access denied" message.
        """
        cfg = self._grid_cfg
        lines = brightness(frame[self._border_ys, self._border_xs]) >= cfg["border_min"]
        left = lines[:, :, :2].any(axis=2).mean(axis=1) >= cfg["border_coverage"]
        right = lines[:, :, 2:].any(axis=2).mean(axis=1) >= cfg["border_coverage"]
        return float((left & right).mean()) >= cfg["intact_fraction"]


def header_shapes(
    frame: np.ndarray,
    cfg: dict[str, Any],
    scale: float,
    shape_size: tuple[int, int],
    count: int,
    upscale: float = 1.0,
) -> list[np.ndarray]:
    """Shapes of the `count` target codes in the header box (text brighter than the box)."""
    crop = Box.from_config(cfg["box"], scale).crop(frame)
    if upscale != 1:
        crop = cv2.resize(crop, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    values = brightness(crop).astype(np.int16)
    background = np.median(values)
    text = values >= background + cfg["text_delta"]
    # the gap between codes is barely wider than between letters: split at the widest ones
    groups = split_at_widest_gaps(np.flatnonzero(text.any(axis=0)), count)
    min_pixels = cfg["min_code_pixels"] * upscale**2
    shapes = []
    for x0, x1 in groups:
        code = values[:, x0 : x1 + 1]
        # each code gets its own threshold between the box and its brightest pixels, which
        # leaves out the glow around the current code
        peak = np.percentile(code, 99)
        mask = code >= background + cfg["text_level"] * (peak - background)
        if np.count_nonzero(mask) >= min_pixels:
            shapes.append(normalize_shape(mask, *shape_size))
    return shapes


def cell_shape(
    frame: np.ndarray, cell: Box, inset: tuple[int, int], shape_size: tuple[int, int], upscale: float
) -> np.ndarray:
    """Normalized text shape of a cell; upscaling first keeps detail when the text is small."""
    crop = cell.inset(*inset).crop(frame)
    if upscale != 1:
        crop = cv2.resize(crop, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    return normalize_shape(text_mask(crop), *shape_size)


def find_target_rows(
    frame: np.ndarray, grid: Grid, shapes: list[np.ndarray], config: dict[str, Any], scale: float
) -> tuple[list[int | None], list[list[float]]]:
    """Row of each column whose text has the same shape as that column's header code, and all scores."""
    matching = config["matching"]
    shape_size = (matching["shape_height"], matching["shape_width"])
    inset_cfg = config["grid"]["text_inset"]
    inset = (round(inset_cfg["x"] * scale), round(inset_cfg["y"] * scale))
    targets: list[int | None] = []
    all_scores = []
    for column, shape in zip(grid.columns, shapes):
        scores = [
            shape_iou(shape, cell_shape(frame, cell, inset, shape_size, matching["upscale"]))
            for cell in column
        ]
        best = int(np.argmax(scores))
        targets.append(best if scores[best] >= matching["min_score"] else None)
        all_scores.append(scores)
    return targets, all_scores


def filled_fractions(interiors: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Share of filled (bright) pixels in each cell: (columns, rows)."""
    return (interiors >= cfg["filled_min"]).mean(axis=(-2, -1))


def filled_row(fractions: np.ndarray, cfg: dict[str, Any]) -> int | None:
    """The filled cell of one column (its highlight or its finished code), if any."""
    best = int(np.argmax(fractions))
    return best if fractions[best] >= cfg["filled_fraction"] else None


def mark_rows(column: np.ndarray, cfg: dict[str, Any]) -> tuple[int, ...]:
    """Cells of one column clearly brighter than its usual cells, but not filled: wrong-press marks."""
    medians = np.median(column.reshape(len(column), -1), axis=1)
    fractions = filled_fractions(column, cfg)
    marked = (medians >= np.median(medians) + cfg["mark_delta"]) & (fractions < cfg["filled_fraction"])
    return tuple(int(r) for r in np.flatnonzero(marked))


# ---- solver ----


@register
class AtmHackSolver(BaseSolver):
    name = "atm_hack"

    def __init__(self, config: dict[str, Any], context: SolverContext | None = None) -> None:
        super().__init__(config, context)
        self.latency_s: float = config["timing"]["latency_ms"] / 1000
        self.grid: Grid | None = None
        self.targets: list[int | None] = []
        self._probe: GridProbe | None = None
        self._header: list[np.ndarray] = []
        self._header_checked = 0.0
        # progress
        self._active = 0
        self._candidate: int | None = None
        self._candidate_frames = 0
        self._stable: dict[int, tuple[int | None, float]] = {}  # column → (filled row, since)
        self._tracker: PatternTracker | None = None
        self._tracked_column: int | None = None
        self._pattern_logged = False
        # presses
        self._awaiting: Press | None = None
        self._last_press_column: int | None = None
        self._marks_before: set[int] = set()
        self.misses = 0
        # attempt lifecycle
        self._first_time: float | None = None
        self._seen = False
        self._hidden_since: float | None = None
        self._last_state: AtmState | None = None
        self._previous_time: float | None = None
        self._frame_interval = 1.0 / config.get("max_fps", 60)

    # ---- perception ----

    def detect_state(self, frame: np.ndarray) -> AtmState:
        now = self.frame_time
        if self._first_time is None:
            self._first_time = now
        self._update_frame_interval(now)
        scale = frame.shape[1] / self.config["region"]["width"]

        if self.grid is None and not self._read_layout(frame, scale):
            return self._hidden(now)
        if not self._probe.intact(frame):
            return self._hidden(now)
        if self._hidden_since is not None:
            log.info("Grid visible again after %.2f s", now - self._hidden_since)
        self._seen, self._hidden_since = True, None
        if now - self._header_checked >= self.config["header"]["check_every_s"]:
            self._header_checked = now
            if self._header_changed(frame, scale):
                log.info("New codes in the header: reading the puzzle again")
                self._reset_progress()
                if not self._read_layout(frame, scale):
                    return self._hidden(now)

        cells_cfg = self.config["cells"]
        interiors = self._probe.interiors(frame)
        filled = [filled_row(fractions, cells_cfg) for fractions in filled_fractions(interiors, cells_cfg)]
        self._update_stability(filled, now)
        state = AtmState(now, True, filled, self._update_active(filled))
        column = state.active
        if column is None:
            return state

        state.target = self.targets[column]
        state.highlight = filled[column]
        state.marks = mark_rows(interiors[column], cells_cfg)
        state.rate = self._track(column, now, state.highlight)
        return state

    def _read_layout(self, frame: np.ndarray, scale: float) -> bool:
        try:
            grid = detect_grid(frame, self.config["grid"], scale)
        except GridNotFoundError as error:
            log.debug("Grid not found: %s", error)
            return False
        shapes = self._header_shapes(frame, scale, grid.size[0])
        if len(shapes) != grid.size[0]:
            log.debug("Header has %d codes for %d columns", len(shapes), grid.size[0])
            return False
        targets, scores = find_target_rows(frame, grid, shapes, self.config, scale)
        self.grid, self.targets, self._header = grid, targets, shapes
        self._probe = GridProbe(grid, self.config, scale)
        best = " ".join(f"{max(s):.2f}/{sorted(s)[-2]:.2f}" for s in scores)
        log.info("Grid %d×%d, target rows %s (best/second match: %s)", *grid.size, targets, best)
        if None in targets:
            log.warning("Some codes did not match any cell well enough (matching.min_score)")
        return True

    @property
    def _shape_size(self) -> tuple[int, int]:
        return self.config["matching"]["shape_height"], self.config["matching"]["shape_width"]

    def _header_shapes(self, frame: np.ndarray, scale: float, count: int) -> list[np.ndarray]:
        upscale = self.config["matching"]["upscale"]
        return header_shapes(frame, self.config["header"], scale, self._shape_size, count, upscale)

    def _header_changed(self, frame: np.ndarray, scale: float) -> bool:
        shapes = self._header_shapes(frame, scale, self.grid.size[0])
        if len(shapes) != len(self._header):
            return False  # partly hidden for a moment; new codes always show complete
        threshold = self.config["matching"]["layout_change_iou"]
        return any(shape_iou(new, old) < threshold for new, old in zip(shapes, self._header))

    def _reset_progress(self) -> None:
        self.grid, self._probe = None, None
        self._active, self._candidate, self._candidate_frames = 0, None, 0
        self._stable.clear()
        self._tracker, self._tracked_column = None, None
        self._awaiting = None

    def _hidden(self, now: float) -> AtmState:
        if self._seen and self._hidden_since is None:
            self._hidden_since = now
            log.info("Grid hidden or covered")
            self.snapshot("hidden")
        return AtmState(now, visible=False)

    def _update_stability(self, filled: list[int | None], now: float) -> None:
        for column, row in enumerate(filled):
            previous = self._stable.get(column)
            if previous is None or previous[0] != row:
                self._stable[column] = (row, now)

    def _locked(self, column: int, now: float) -> bool:
        """The column's filled cell has not moved for progress.locked_s: a finished code."""
        row, since = self._stable.get(column, (None, now))
        return row is not None and now - since >= self.config["progress"]["locked_s"]

    def _update_active(self, filled: list[int | None]) -> int | None:
        """Rightmost column with a filled cell; it only advances after a few frames in a row."""
        rightmost = max((c for c, row in enumerate(filled) if row is not None), default=None)
        if rightmost is not None and rightmost > self._active:
            if rightmost == self._candidate:
                self._candidate_frames += 1
            else:
                self._candidate, self._candidate_frames = rightmost, 1
            if self._candidate_frames >= self.config["progress"]["confirm_frames"]:
                log.info("Column %d active", rightmost)
                self._active, self._candidate = rightmost, None
        else:
            self._candidate = None
        return self._active

    def _track(self, column: int, now: float, highlight: int | None) -> float | None:
        """Feed the tracker of the active column (each column learns its own pattern)."""
        timing = self.config["timing"]
        if self._tracker is None or self._tracked_column != column:
            self._tracker = PatternTracker(
                self.grid.size[1], timing["history_s"], timing["min_steps"], timing["max_jitter"],
                timing["confirmations"], timing["flicker_fraction"],
            )
            self._tracked_column, self._pattern_logged = column, False
        self._tracker.observe(now, highlight)
        period = self._tracker.period
        if period and not self._pattern_logged:
            path = self._tracker.path()
            if len(path) == self.grid.size[1]:
                start = path.index(min(path))
                order = " ".join(str(r) for r in path[start:] + path[:start])
                log.info("Column %d: one step every %.0f ms, order %s", column, period * 1000, order)
                self._pattern_logged = True
        return self._tracker.rate

    def _update_frame_interval(self, now: float) -> None:
        if self._previous_time is not None and now > self._previous_time:
            self._frame_interval = 0.8 * self._frame_interval + 0.2 * (now - self._previous_time)
        self._previous_time = now

    # ---- verification ----

    def is_solved(self, state: AtmState) -> bool:
        if self.grid is None or self._last_press_column != self.grid.size[0] - 1:
            return False
        last = self.grid.size[0] - 1
        if state.visible:
            # every column holds a code, and the last one stopped where we pressed
            return all(row is not None for row in state.filled) and self._locked(last, state.time)
        # the puzzle may close right after the last code
        return self._hidden_for(state.time) >= self.config["attempt"]["lost_timeout_s"]

    def is_failed(self, state: AtmState) -> str | None:
        attempt = self.config["attempt"]
        if not self._seen and state.time - self._first_time >= attempt["start_timeout_s"]:
            return "puzzle not found: open the ATM hack before activating"
        if self._seen and self._hidden_for(state.time) >= attempt["lost_timeout_s"]:
            return f"puzzle closed or covered (access denied?) after {self.misses} miss(es)"
        if self.misses >= attempt["max_misses"]:
            return (
                f"stopped after {self.misses} misses (a 3rd locks you out); "
                f"latency is {self.latency_s * 1000:.0f} ms, check the debug log"
            )
        return None

    def _hidden_for(self, now: float) -> float:
        return 0.0 if self._hidden_since is None else now - self._hidden_since

    # ---- decision and action ----

    def solve(self, state: AtmState) -> Press | None:
        self._last_state = state
        if not state.visible or state.active is None or state.target is None or self._tracker is None:
            return None
        if self._awaiting is not None and not self._judge_press(state):
            return None

        # no press until the step period and the path to the target are known: reacting on
        # sight lands late at these speeds, and the order of the rows changes between attempts
        timing = self.config["timing"]
        landing = self._tracker.next_time(state.target, state.time + self.latency_s, timing["phase"])
        if landing is None:
            return None
        press_at = landing - self.latency_s
        if press_at - state.time <= timing["commit_frames"] * self._frame_interval:
            return Press(press_at, state.active, state.target)
        return None

    def execute(self, action: Press) -> None:
        ctx = self._require_context()
        ctx.stop.sleep_until(action.at)
        pressed_at = time.perf_counter()
        self.hold(self.config["timing"]["key"], self.config["timing"]["key_hold_s"])
        self._awaiting = Press(pressed_at, action.column, action.row)
        self._last_press_column = action.column
        self._marks_before = set(self._last_state.marks) if self._last_state else set()
        log.info(
            "Press: column %d row %d, %.1f ms after plan, speed %.1f rows/s, latency %.0f ms",
            action.column, action.row, (pressed_at - action.at) * 1000,
            self._tracker.rate or 0, self.latency_s * 1000,
        )
        self.snapshot(f"press_c{action.column}")

    def _judge_press(self, state: AtmState) -> bool:
        """Decide whether the last press worked; True when a new press may be planned."""
        press = self._awaiting
        if state.active > press.column:
            log.info("Column %d done", press.column)
            self._awaiting = None
            return True
        elapsed = state.time - press.at
        timing = self.config["timing"]
        if elapsed < timing["confirm_min_s"] + self.latency_s:
            return False
        row = state.filled[press.column]
        if row == press.row and self._locked(press.column, state.time):
            return False  # locked where we pressed: done (the last column ends the attempt)
        if not ((row is not None and row != press.row) or elapsed > timing["confirm_timeout_s"]):
            return False

        self.misses += 1
        new_marks = set(state.marks) - self._marks_before
        if len(new_marks) == 1:
            mark = new_marks.pop()
            log.warning(
                "Miss %d on column %d: landed on row %d instead of %d",
                self.misses, press.column, mark, press.row,
            )
            self._adjust_latency(press, mark)
        else:
            log.warning(
                "Miss %d on column %d with no wrong-press mark (marks now %s): the key may not "
                "have reached the game", self.misses, press.column, sorted(state.marks),
            )
        self.snapshot(f"miss_c{press.column}")
        self._awaiting = None
        return True

    def _adjust_latency(self, press: Press, wrong_row: int) -> None:
        """A miss marks the row highlighted when the press landed: shift by the steps it was off.

        Steps are counted along the learned path, since the rows are not visited in order.
        """
        timing = self.config["timing"]
        tracker = self._tracker
        if tracker is None or not tracker.rate or not timing["auto_adjust_latency"]:
            return
        after = tracker.steps_between(press.row, wrong_row)
        before = tracker.steps_between(wrong_row, press.row)
        if after is None or before is None:
            return
        late_by = after if after <= before else -before  # >0 late, <0 early
        if not late_by:
            return
        previous = self.latency_s
        self.latency_s = min(max(0.0, previous + late_by / tracker.rate), timing["max_latency_ms"] / 1000)
        log.warning(
            "Press landed %d step(s) %s: latency %.0f → %.0f ms (set timing.latency_ms to keep it)",
            abs(late_by), "late" if late_by > 0 else "early", previous * 1000, self.latency_s * 1000,
        )

    # ---- debug ----

    def draw_debug(self, frame: np.ndarray, state: AtmState) -> np.ndarray:
        image = frame.copy()
        if self.grid is not None and state.visible:
            for c, column in enumerate(self.grid.columns):
                for r, cell in enumerate(column):
                    color = _GREY
                    if r == state.filled[c]:
                        color = _WHITE if c == state.active else _YELLOW
                    if c == state.active and r in state.marks:
                        color = _RED
                    if r == self.targets[c]:
                        color = _GREEN
                    thickness = 1 if color is _GREY else 2
                    cv2.rectangle(image, (cell.x, cell.y), (cell.x + cell.w, cell.y + cell.h), color, thickness)
        filled = ",".join("-" if f is None else str(f) for f in state.filled) or "-"
        rate = f"{state.rate:.1f}" if state.rate else "-"
        lines = [
            f"visible {state.visible}  active {state.active}  target {state.target}  "
            f"highlight {state.highlight}  marks {list(state.marks)}",
            f"filled [{filled}]  speed {rate} rows/s  latency {self.latency_s * 1000:.0f} ms  "
            f"misses {self.misses}",
        ]
        height = image.shape[0]
        cv2.rectangle(image, (0, height - 40), (image.shape[1], height), (0, 0, 0), -1)
        for i, text in enumerate(lines):
            cv2.putText(image, text, (6, height - 24 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.4, _WHITE, 1)
        return image
