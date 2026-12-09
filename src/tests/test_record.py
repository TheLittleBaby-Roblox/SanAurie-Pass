"""Capture naming and PNG round trip used by the recorder."""

from datetime import datetime
from pathlib import Path

import numpy as np

from app.capture import load_image, save_png
from tools.record import capture_path


def test_capture_path_includes_puzzle_time_and_resolution(tmp_path: Path) -> None:
    now = datetime(2026, 10, 30, 22, 45, 1, 123456)
    path = capture_path(tmp_path, "lockpick", 1920, 1080, now)
    assert path == tmp_path / "lockpick" / "20261030_224501_123_1920x1080.png"


def test_png_round_trip_with_non_ascii_path(tmp_path: Path) -> None:
    image = np.random.default_rng(0).integers(0, 256, (20, 30, 3), dtype=np.uint8)
    path = tmp_path / "señal" / "captura.png"
    save_png(path, image)
    assert np.array_equal(load_image(path), image)
