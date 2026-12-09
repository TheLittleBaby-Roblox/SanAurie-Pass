"""Coordinate conversion and window lookup."""

import pytest

from app.calibration import Calibration, WindowInfo, WindowNotFoundError, calibrate
from app.capture import Region


@pytest.fixture
def half_scale() -> Calibration:
    return Calibration(WindowInfo(hwnd=1, left=200, top=100, width=960, height=540), 0.5, 0.5)


def test_to_screen_applies_offset_and_scale(half_scale) -> None:
    assert half_scale.to_screen(0, 0) == (200, 100)
    assert half_scale.to_screen(1920, 1080) == (1160, 640)


def test_region_to_screen(half_scale) -> None:
    assert half_scale.region_to_screen(Region(100, 50, 400, 200)) == Region(250, 125, 200, 100)


def test_region_never_collapses(half_scale) -> None:
    assert half_scale.region_to_screen(Region(0, 0, 1, 1)) == Region(200, 100, 1, 1)


def test_client_region(half_scale) -> None:
    assert half_scale.client_region() == Region(200, 100, 960, 540)


def test_calibrate_without_window() -> None:
    settings = {"title": "No window has this title 3f9c1e", "base_resolution": [1920, 1080]}
    with pytest.raises(WindowNotFoundError):
        calibrate(settings)
