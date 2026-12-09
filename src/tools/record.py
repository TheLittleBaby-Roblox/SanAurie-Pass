"""Records captures of the Roblox window to build the puzzle catalog.

Usage (from the repo root, with the environment active):
    python src/tools/record.py --puzzle lockpick
    python src/tools/record.py --puzzle atm_hack --crop --fps 60

Default keys (config/settings.yaml > record): F8 saves one capture, F7 starts/stops
continuous recording, F12 exits. Captures go to data/captures/<puzzle>/ named
<timestamp>_<width>x<height>.png, where width × height is the Roblox window size.
--crop keeps only the puzzle region from config/puzzles/<puzzle>.yaml (smaller, faster).
"""

import argparse
import logging
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# Running as a script puts src/tools/ on sys.path; `app` lives one level up
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.calibration import WindowNotFoundError, calibrate  # noqa: E402
from app.capture import Region, ScreenCapture, save_png  # noqa: E402
from app.config import load_puzzle_configs, load_settings, resolve_path  # noqa: E402
from app.hotkeys import HotkeyManager  # noqa: E402

log = logging.getLogger("record")

# How often the main loop checks the hotkey flags (time.sleep is high resolution on 3.11+)
POLL_INTERVAL_S = 0.002


def capture_path(output_dir: Path, puzzle: str, width: int, height: int, now: datetime) -> Path:
    """Path for a capture: <output_dir>/<puzzle>/<YYYYmmdd_HHMMSS_mmm>_<w>x<h>.png."""
    stamp = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return output_dir / puzzle / f"{stamp}_{width}x{height}.png"


class Recorder:
    """Saves captures of the client area (or of the puzzle region) when the hotkeys ask for it."""

    def __init__(self, settings: dict, puzzle: str, fps: float, crop: Region | None) -> None:
        self._window_settings = settings["window"]
        self._record_settings = settings["record"]
        self._output_dir = resolve_path(self._record_settings["output_dir"])
        self._puzzle = puzzle
        self._interval = 1.0 / fps
        self._crop = crop  # in base coordinates
        self._capture = ScreenCapture()
        self._snap = threading.Event()
        self._burst = threading.Event()
        self._exit = threading.Event()
        # PNG encoding runs on its own thread so it does not slow the capture rate
        self._pending: queue.Queue[tuple[Path, np.ndarray] | None] = queue.Queue()
        self._writer = threading.Thread(target=self._write_loop, name="png-writer", daemon=True)
        self._missing_window_logged = False
        self._burst_frames = 0
        self._burst_started = 0.0
        self.saved = 0

    def toggle_burst(self) -> None:
        if self._burst.is_set():
            self._burst.clear()
        else:
            self._burst.set()

    def run(self) -> None:
        rec = self._record_settings
        hotkeys = HotkeyManager(rec["exit_key"], self._exit.set)
        hotkeys.add(rec["snap_key"], self._snap.set)
        hotkeys.add(rec["burst_key"], self.toggle_burst)
        hotkeys.start()
        self._writer.start()
        log.info(
            "Recording %r into %s at up to %.0f fps%s — %s: capture, %s: continuous, %s: exit",
            self._puzzle, self._output_dir / self._puzzle, 1 / self._interval,
            " (puzzle region only)" if self._crop else "",
            rec["snap_key"], rec["burst_key"], rec["exit_key"],
        )

        next_burst = 0.0
        bursting = False
        try:
            while not self._exit.is_set():
                now = time.perf_counter()
                if self._burst.is_set() != bursting:
                    bursting = self._burst.is_set()
                    self._report_burst(bursting, now)
                burst_due = bursting and now >= next_burst
                if self._snap.is_set() or burst_due:
                    self._snap.clear()
                    if burst_due:
                        next_burst = max(next_burst + self._interval, now)
                        self._burst_frames += 1
                    self._save_one()
                time.sleep(POLL_INTERVAL_S)
        finally:
            hotkeys.stop()
            self._capture.close()
            self._pending.put(None)
            self._writer.join()
        log.info("%d captures saved", self.saved)

    def _report_burst(self, started: bool, now: float) -> None:
        if started:
            self._burst_frames, self._burst_started = 0, now
            log.info("Continuous recording started")
        else:
            elapsed = max(now - self._burst_started, 1e-9)
            log.info(
                "Continuous recording stopped: %d frames in %.1f s (%.1f fps)",
                self._burst_frames, elapsed, self._burst_frames / elapsed,
            )

    def _save_one(self) -> None:
        try:
            calibration = calibrate(self._window_settings)
        except WindowNotFoundError as error:
            if not self._missing_window_logged:
                log.warning("%s", error)
                self._missing_window_logged = True
            return
        self._missing_window_logged = False
        window = calibration.window
        region = calibration.region_to_screen(self._crop) if self._crop else calibration.client_region()
        image = self._capture.grab(region)
        path = capture_path(self._output_dir, self._puzzle, window.width, window.height, datetime.now())
        self._pending.put((path, image))
        self.saved += 1

    def _write_loop(self) -> None:
        while (item := self._pending.get()) is not None:
            save_png(*item)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--puzzle", help="subfolder for the captures (puzzle name)")
    parser.add_argument("--fps", type=float, help="continuous recording rate (default: record.burst_fps)")
    parser.add_argument(
        "--crop", action="store_true", help="keep only the region from config/puzzles/<puzzle>.yaml"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    settings = load_settings()
    puzzle = args.puzzle or settings["record"]["default_puzzle"]
    crop = None
    if args.crop:
        puzzles = load_puzzle_configs()
        if puzzle not in puzzles:
            log.error("--crop needs config/puzzles/%s.yaml", puzzle)
            return 1
        crop = Region.from_config(puzzles[puzzle]["region"])
    fps = args.fps or settings["record"]["burst_fps"]
    Recorder(settings, puzzle, fps, crop).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
