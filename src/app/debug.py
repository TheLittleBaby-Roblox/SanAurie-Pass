"""Debug dumps: what was captured and what the solver saw, to review failures.

Each attempt gets a folder debug/<timestamp>_<puzzle>/ with:
- log.tsv: one line per frame (time, ms spent, state, action);
- events.log: every log message of the attempt (presses, misses, decisions);
- snapshot PNGs taken by the solver at key moments (e.g. each press);
- last_frames/: the last `buffer_frames` frames, raw and annotated (a black box);
- optionally every Nth frame as it happens (save_every_n_frames; slows the loop).
"""

import logging
from collections import deque
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from app.capture import save_png
from app.config import resolve_path

LOG_HEADER = "frame\telapsed_s\tgrab_ms\tframe_ms\tstate\taction\n"
Annotate = Callable[[], np.ndarray | None]

log = logging.getLogger(__name__)


class DebugRecorder:
    """Saves frames, annotated images, a per-frame log and the attempt's log messages."""

    def __init__(self, settings: dict[str, Any], puzzle_name: str) -> None:
        self.enabled = bool(settings["enabled"])
        self._every_n = int(settings.get("save_every_n_frames", 0))
        self._buffer: deque[tuple[int, np.ndarray, Annotate]] = deque(
            maxlen=max(1, int(settings.get("buffer_frames", 1)))
        )
        self._log_file = None
        self._handler: logging.Handler | None = None
        self._previous_level = logging.NOTSET
        self.directory: Path | None = None
        if self.enabled:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.directory = resolve_path(settings["output_dir"]) / f"{stamp}_{puzzle_name}"
            self.directory.mkdir(parents=True, exist_ok=True)
            self._log_file = open(self.directory / "log.tsv", "w", encoding="utf-8")
            self._log_file.write(LOG_HEADER)

    def attach_log(self) -> None:
        """Copy every `app.*` log message (DEBUG included) into events.log while the attempt runs."""
        if not self.enabled:
            return
        self._handler = logging.FileHandler(self.directory / "events.log", encoding="utf-8")
        self._handler.setFormatter(
            logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
        )
        logger = logging.getLogger("app")
        self._previous_level = logger.level
        logger.setLevel(logging.DEBUG)
        logger.addHandler(self._handler)

    def record(
        self,
        index: int,
        elapsed_s: float,
        grab_ms: float,
        frame_ms: float,
        frame: np.ndarray,
        state: Any,
        action: Any,
        annotate: Annotate,
    ) -> None:
        """Log one frame and keep it in the black box (annotate is called only when saving).

        grab_ms is the capture alone; frame_ms adds detection and decision.
        """
        if not self.enabled:
            return
        self._log_file.write(
            f"{index}\t{elapsed_s:.4f}\t{grab_ms:.1f}\t{frame_ms:.1f}\t{state!r}\t{action!r}\n"
        )
        self._buffer.append((index, frame, annotate))
        if self._every_n and index % self._every_n == 0:
            self._save(self.directory, index, frame, annotate)

    def snapshot(self, index: int, frame: np.ndarray, annotate: Annotate, tag: str) -> None:
        """Save the current frame right away, e.g. at the moment of a press."""
        if self.enabled:
            self._save(self.directory, index, frame, annotate, tag)

    def finish(self, summary: str) -> None:
        """Write the result, dump the black box and stop copying log messages."""
        if not self.enabled:
            return
        (self.directory / "result.txt").write_text(summary + "\n", encoding="utf-8")
        for index, frame, annotate in self._buffer:
            self._save(self.directory / "last_frames", index, frame, annotate)
        self._buffer.clear()
        self._log_file.close()
        if self._handler is not None:
            logger = logging.getLogger("app")
            logger.removeHandler(self._handler)
            logger.setLevel(self._previous_level)
            self._handler.close()
            self._handler = None

    @staticmethod
    def _save(folder: Path, index: int, frame: np.ndarray, annotate: Annotate, tag: str = "") -> None:
        """Save a frame and its annotated version; a debug problem never stops the solver."""
        suffix = f"_{tag}" if tag else ""
        try:
            save_png(folder / f"{index:05d}{suffix}_frame.png", frame)
            annotated = annotate()
            if annotated is not None:
                save_png(folder / f"{index:05d}{suffix}_seen.png", annotated)
        except Exception:
            log.exception("Could not save debug frame %d%s", index, suffix)
