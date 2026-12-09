"""PatternTracker: learning the step period and the path of a looping highlight."""

import csv
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from app.timing import PatternTracker

DATA = Path(__file__).parent / "data"
SEQUENTIAL = list(range(12))
ZIGZAG = [0, 11, 1, 10, 2, 9, 3, 8, 4, 7, 5, 6]  # seen in a real attempt


def tracker() -> PatternTracker:
    return PatternTracker(
        size=12, history_s=1.5, min_steps=6, max_jitter=0.25, confirmations=2, flicker_fraction=0.4
    )


def highlight(order: list[int], period: float, offset: float = 0.0) -> Callable[[float], int]:
    """Row highlighted at time t when the highlight steps through `order` every `period` s."""
    return lambda t: order[int((t + offset) / period) % len(order)]


def feed(t: PatternTracker, row_at: Callable[[float], int], fps: float, start: float, end: float) -> None:
    for time in np.arange(start, end, 1 / fps):
        t.observe(float(time), row_at(float(time)))


# 97 fps: frames drift against the 50 ms steps, as in reality (no fixed phase between them)
FPS = 97


@pytest.mark.parametrize("order", [SEQUENTIAL, ZIGZAG], ids=["sequential", "zigzag"])
def test_learns_the_period_and_the_path(order) -> None:
    t = tracker()
    feed(t, highlight(order, 0.05), fps=FPS, start=0, end=1.5)  # 2.5 laps
    assert t.period == pytest.approx(0.05, rel=0.03)
    assert t.path(order[0]) == order


@pytest.mark.parametrize("order", [SEQUENTIAL, ZIGZAG], ids=["sequential", "zigzag"])
def test_predicts_the_next_time_of_the_target(order) -> None:
    t = tracker()
    feed(t, highlight(order, 0.05), fps=FPS, start=0, end=1.5)
    # the target's next window after 1.5 s, and its middle
    step = next(k for k in range(30, 60) if order[k % 12] == 7)
    assert t.next_time(target=7, not_before=1.5, phase=0.5) == pytest.approx((step + 0.5) * 0.05, abs=0.005)


def test_waits_for_confirmed_links() -> None:
    t = tracker()
    feed(t, highlight(ZIGZAG, 0.05), fps=FPS, start=0, end=0.62)  # just over one lap
    assert t.period is not None
    assert t.next_time(target=6, not_before=0.62, phase=0.5) is None  # links seen only once
    feed(t, highlight(ZIGZAG, 0.05), fps=FPS, start=0.62, end=1.3)
    assert t.next_time(target=6, not_before=1.3, phase=0.5) is not None


def test_steps_almost_as_short_as_a_frame() -> None:
    """At 60 fps, 20 ms steps change every frame or every other one: timing alone would
    take some changes for two steps; the learned path says they are one."""
    t = tracker()
    feed(t, highlight(ZIGZAG, 0.02), fps=60, start=0, end=1.5)
    assert t.period == pytest.approx(0.02, rel=0.05)
    assert t.path(0) == ZIGZAG


def test_flickers_are_ignored() -> None:
    """At a transition a frame may show the old cell again; that is not a step."""
    t = tracker()
    row_at = highlight(ZIGZAG, 0.06)
    previous = None
    for time in np.arange(0, 1.6, 1 / 100):
        row = row_at(float(time))
        t.observe(float(time), row)
        if previous is not None and row != previous:
            t.observe(float(time) + 0.004, previous)  # one flicker frame
            t.observe(float(time) + 0.008, row)
        previous = row
    assert t.ignored > 0
    assert t.path(0) == ZIGZAG
    assert t.period == pytest.approx(0.06, rel=0.05)


def test_irregular_steps_are_not_trusted() -> None:
    """Steps that keep switching between fast and slow cannot be predicted."""
    t = tracker()
    time, row = 0.0, 0
    while time < 3.0:
        t.observe(time, row)
        time += 0.03 if int(time / 0.4) % 2 else 0.12
        row = (row + 1) % 12
    assert t.period is None


def test_steps_between_follows_the_learned_path() -> None:
    t = tracker()
    feed(t, highlight(ZIGZAG, 0.05), fps=100, start=0, end=1.5)
    assert t.steps_between(0, 11) == 1
    assert t.steps_between(11, 0) == 11
    assert t.steps_between(9, 4) == 3  # 9 → 3 → 8 → 4


def load_timeline() -> list[tuple[float, int | None]]:
    with open(DATA / "atm_zigzag_timeline.csv", encoding="utf-8") as f:
        return [(float(r["time_s"]), int(r["row"]) if r["row"] else None) for r in csv.DictReader(f)]


def test_real_attempt_zigzag() -> None:
    """Column 1 of a real attempt (60 fps): learns the zigzag and predicts every later step."""
    timeline = load_timeline()
    t = tracker()
    learn_until = 4.0
    for time, row in timeline:
        if time >= learn_until:
            break
        t.observe(time, row)
    assert t.period == pytest.approx(0.1167, rel=0.03)
    assert t.path(0) == ZIGZAG

    # predict when each later row change happens and compare with when it was first seen
    errors = []
    previous = None
    for time, row in timeline:
        if time < learn_until or row is None:
            continue
        if row != previous and previous is not None:
            predicted = t.next_time(target=row, not_before=time - 0.06, phase=0.0)
            errors.append(time - predicted)  # seen at most one frame (~17 ms) after it began
        t.observe(time, row)
        previous = row
    errors = np.array(errors)
    assert len(errors) > 30
    assert np.all((errors > -0.01) & (errors < 0.03)), errors.round(3)
