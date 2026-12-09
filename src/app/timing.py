"""Learns how a highlight moves (its step period and its path) and predicts it."""

from collections import deque

import numpy as np


class PatternTracker:
    """Follows a highlight that visits `size` positions in a fixed cyclic order.

    The highlight takes one step every `period` seconds. The order changes between attempts
    (top to bottom, zigzag from the ends to the middle, ...), so it is learned: changes seen
    one step apart teach which position follows which, and a link counts once it has been
    seen `confirmations` times. With the path known, the steps between two observations come
    from the path (the capture may miss some); the period is the slope of change times against
    step counts, and the motion is trusted only while the changes stay on that grid.
    A return to the previous position, or a change much shorter than a period, is a flicker.
    """

    def __init__(
        self,
        size: int,
        history_s: float,
        min_steps: int,
        max_jitter: float,
        confirmations: int,
        flicker_fraction: float,
        anchor_changes: int = 3,
    ) -> None:
        self.size = size
        self._history_s = history_s
        self._min_steps = min_steps
        self._max_jitter = max_jitter
        self._confirmations = confirmations
        self._flicker_fraction = flicker_fraction
        self._anchor_changes = anchor_changes
        self._row: int | None = None
        self._previous: int | None = None
        self._last_seen = 0.0
        self._changes: deque[tuple[float, int]] = deque()  # (estimated time, new position)
        self._next: dict[int, tuple[int, int]] = {}  # position → (successor, times seen)
        self._estimate: tuple[float, float] | None = None  # (period, start of the current position)
        self._dirty = True
        self.ignored = 0  # changes dropped as flickers

    # ---- observation ----

    def observe(self, time: float, row: int | None) -> None:
        """Feed the highlighted position seen in a frame captured at `time` (None = not visible)."""
        if row is None:
            return
        if self._row is None:
            self._row, self._last_seen = row, time
            return
        if row == self._row:
            self._last_seen = time
            return
        if row == self._previous:
            self.ignored += 1  # the cell it just left, shown again during the transition
            return

        change = (self._last_seen + time) / 2  # it happened between the previous frame and this one
        period = self.period
        if self._changes:
            interval = change - self._changes[-1][0]
            if period is not None and interval < self._flicker_fraction * period:
                self.ignored += 1
                return
            known = self._steps(self._row, row)
            if known == 1 or (known is None and (period is None or interval < 1.5 * period)):
                self._learn(self._row, row)

        self._changes.append((change, row))
        while self._changes and self._changes[0][0] < change - self._history_s:
            self._changes.popleft()
        self._previous, self._row, self._last_seen = self._row, row, time
        self._dirty = True

    def _learn(self, row: int, successor: int) -> None:
        known, seen = self._next.get(row, (None, 0))
        self._next[row] = (successor, seen + 1 if known == successor else 1)

    # ---- what has been learned ----

    @property
    def period(self) -> float | None:
        """Seconds per step, or None while the steps are too few or too irregular."""
        estimate = self._estimated()
        return estimate[0] if estimate else None

    @property
    def rate(self) -> float | None:
        """Steps per second."""
        period = self.period
        return 1 / period if period else None

    def path(self, start: int | None = None) -> list[int]:
        """Positions in visiting order from `start` (default: the current one), as far as confirmed."""
        row = self._row if start is None else start
        path: list[int] = []
        while row is not None and row not in path:
            path.append(row)
            successor, seen = self._next.get(row, (None, 0))
            row = successor if seen >= self._confirmations else None
        return path

    def steps_between(self, start: int, end: int) -> int | None:
        """Steps along the confirmed path from `start` to `end`, if known."""
        return self._steps(start, end)

    def next_time(self, target: int, not_before: float, phase: float) -> float | None:
        """Earliest time ≥ `not_before` when the highlight is `phase` (0..1) into `target`.

        None until the period and the confirmed path from the current position reach `target`.
        """
        estimate = self._estimated()
        if estimate is None:
            return None
        period, start = estimate
        path = self.path()
        if target not in path:
            return None
        step = path.index(target)
        cycle = len(path) if len(path) == self.size else None
        time = start + (step + phase) * period
        while time < not_before:
            if cycle is None:
                return None  # would need the path beyond what is confirmed
            time += cycle * period
        return time

    # ---- estimates ----

    def _steps(self, start: int, end: int) -> int | None:
        path = self.path(start)
        return path.index(end) if end in path else None

    def _estimated(self) -> tuple[float, float] | None:
        if self._dirty:
            self._estimate = self._fit()
            self._dirty = False
        return self._estimate

    def _fit(self) -> tuple[float, float] | None:
        """Period = slope of change times against step counts; None if they stray off the grid."""
        if len(self._changes) < self._min_steps + 1:
            return None
        times = np.array([t for t, _ in self._changes])
        rows = [r for _, r in self._changes]
        intervals = np.diff(times)
        rough = float(np.median(intervals))
        if rough <= 0:
            return None
        steps = []
        for (a, b), interval in zip(zip(rows, rows[1:]), intervals):
            by_path = self._steps(a, b)
            by_time = max(1, round(interval / rough))
            # the path knows how many steps happened; timing alone confuses 1 step and 2
            steps.append(by_path if by_path is not None and 1 <= by_path <= by_time + 1 else by_time)
        counts = np.concatenate(([0], np.cumsum(steps)))
        period, offset = np.polyfit(counts, times, 1)
        if period <= 0:
            return None
        residuals = times - (offset + period * counts)
        if np.median(np.abs(residuals)) > self._max_jitter * period:
            return None
        # when the current position began, anchored on the last few changes
        start = float(offset + period * counts[-1] + np.median(residuals[-self._anchor_changes :]))
        return float(period), start
