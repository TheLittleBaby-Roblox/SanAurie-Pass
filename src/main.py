"""Entry point: floating panel + global hotkeys.

Usage (from the repo root, with the environment active):
    python src/main.py            # normal
    python src/main.py --debug    # every attempt saves src/debug/<timestamp>_<puzzle>/
"""

import argparse
import logging
import signal
import sys

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from app import __version__
from app.config import load_settings
from app.hotkeys import HotkeyManager
from app.runner import SolverRunner
from app.safety import StopSignal
from app.ui.panel import Panel, PanelBridge

# Gives Python a chance to handle Ctrl+C while the Qt loop is running
SIGNAL_POLL_MS = 200


def main() -> int:
    parser = argparse.ArgumentParser(description="San Aurie heist puzzle assistant")
    parser.add_argument(
        "--debug", action="store_true", help="save what each attempt saw and log every decision"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # third-party libraries stay quiet even in debug mode
    for noisy in ("PIL", "matplotlib", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger(__name__).info("San Aurie Assistant v%s", __version__)
    settings = load_settings()
    if args.debug:
        settings["debug"]["enabled"] = True

    # QApplication first: it sets the process DPI mode before mss or ctypes do
    app = QApplication(sys.argv[:1])
    bridge = PanelBridge()
    stop = StopSignal()
    runner = SolverRunner(settings, stop, bridge.status.emit, bridge.finished.emit)
    panel = Panel(settings, runner, bridge)

    def panic() -> None:
        # Runs on the pynput thread: stop right away, without waiting for the Qt loop
        runner.stop()
        bridge.status.emit("Stopped (panic key)")

    keys = settings["hotkeys"]
    hotkeys = HotkeyManager(keys["panic"], panic)
    hotkeys.add(keys["toggle_panel"], bridge.toggle_requested.emit)
    if keys.get("calibrate"):
        hotkeys.add(keys["calibrate"], bridge.calibrate_requested.emit)
    for name, combo in (keys.get("solvers") or {}).items():
        hotkeys.add(combo, lambda name=name: bridge.start_requested.emit(name))
    hotkeys.start()

    signal.signal(signal.SIGINT, lambda *_: app.quit())
    timer = QTimer()
    timer.start(SIGNAL_POLL_MS)
    timer.timeout.connect(lambda: None)

    panel.show()
    try:
        return app.exec()
    finally:
        runner.stop()
        hotkeys.stop()


if __name__ == "__main__":
    sys.exit(main())
