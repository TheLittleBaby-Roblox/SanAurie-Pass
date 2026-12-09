"""Screen region capture with mss."""

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mss
import numpy as np


@dataclass(frozen=True)
class Region:
    """Rectangle in pixels."""

    left: int
    top: int
    width: int
    height: int

    @classmethod
    def from_config(cls, data: dict[str, Any]) -> "Region":
        """Build a region from the {x, y, width, height} block in config/puzzles/."""
        return cls(int(data["x"]), int(data["y"]), int(data["width"]), int(data["height"]))

    def as_mss(self) -> dict[str, int]:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}


class ScreenCapture:
    """Captures screen regions; keeps one mss instance per thread."""

    def __init__(self) -> None:
        self._local = threading.local()

    def _sct(self) -> mss.MSS:
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss.mss()
            self._local.sct = sct
        return sct

    def grab(self, region: Region) -> np.ndarray:
        """Return the region as a BGR uint8 image, ready for OpenCV."""
        shot = self._sct().grab(region.as_mss())
        return np.ascontiguousarray(np.asarray(shot)[:, :, :3])

    def close(self) -> None:
        """Release the current thread's mss instance."""
        sct = getattr(self._local, "sct", None)
        if sct is not None:
            sct.close()
            self._local.sct = None


def save_png(path: Path, image: np.ndarray) -> None:
    """Write a PNG, creating folders; cv2.imwrite fails on non-ASCII Windows paths."""
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Could not encode {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.tobytes())


def load_image(path: Path) -> np.ndarray:
    """Read an image as BGR; the counterpart of save_png for tests and tools."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read the image {path}")
    return image
