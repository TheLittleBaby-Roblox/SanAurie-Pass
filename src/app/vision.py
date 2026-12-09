"""Small OpenCV/NumPy helpers shared by solvers."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    """Rectangle in frame pixels (relative to the captured region)."""

    x: int
    y: int
    w: int
    h: int

    @classmethod
    def from_config(cls, data: dict[str, Any], scale: float = 1.0) -> "Box":
        """Build from {x, y, width, height} measured at the base resolution."""
        return cls(
            round(data["x"] * scale),
            round(data["y"] * scale),
            round(data["width"] * scale),
            round(data["height"] * scale),
        )

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.y : self.y + self.h, self.x : self.x + self.w]

    def inset(self, dx: int, dy: int) -> "Box":
        return Box(self.x + dx, self.y + dy, max(1, self.w - 2 * dx), max(1, self.h - 2 * dy))


def brightness(bgr: np.ndarray) -> np.ndarray:
    """Black-and-white view where every hue counts the same: the brightest channel per pixel.

    Plain grayscale would make blue text nearly black and yellow nearly white. The channels
    are the last axis, so it also works on stacks of pixels gathered from several cells.
    """
    return bgr.max(axis=-1)


def runs(values: np.ndarray, min_length: int = 1) -> list[tuple[int, int]]:
    """[start, end) of every run of True values in a 1-D array, at least `min_length` long."""
    padded = np.concatenate(([False], values.astype(bool), [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_length]


def group_positions(positions: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """Cluster sorted indices into [first, last] groups split where the gap exceeds `max_gap`."""
    if len(positions) == 0:
        return []
    groups = []
    start = previous = int(positions[0])
    for position in positions[1:]:
        position = int(position)
        if position - previous > max_gap:
            groups.append((start, previous))
            start = position
        previous = position
    groups.append((start, previous))
    return groups


def split_at_widest_gaps(positions: np.ndarray, parts: int) -> list[tuple[int, int]]:
    """Split sorted indices into `parts` [first, last] groups at the widest gaps between them."""
    if len(positions) == 0:
        return []
    gaps = np.diff(positions)
    real = np.flatnonzero(gaps > 1)
    cuts = sorted(real[np.argsort(gaps[real])[::-1][: parts - 1]])
    bounds = [0, *(int(c) + 1 for c in cuts), len(positions)]
    return [(int(positions[a]), int(positions[b - 1])) for a, b in zip(bounds, bounds[1:])]


def text_mask(bgr: np.ndarray) -> np.ndarray:
    """Text pixels of a single-label crop; works for light-on-dark and dark-on-light."""
    _, binary = cv2.threshold(brightness(bgr), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.mean() > 127:  # mostly bright: filled background with dark text
        binary = 255 - binary
    return binary > 0


def normalize_shape(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Crop a mask to its content and fit it, keeping proportions, centered in height × width."""
    canvas = np.zeros((height, width), np.float32)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return canvas
    content = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.float32)
    factor = min(height / content.shape[0], width / content.shape[1])
    new_h = max(1, round(content.shape[0] * factor))
    new_w = max(1, round(content.shape[1] * factor))
    resized = cv2.resize(content, (new_w, new_h), interpolation=cv2.INTER_AREA)
    y0, x0 = (height - new_h) // 2, (width - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def shape_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two normalized shapes."""
    a, b = a > 0.5, b > 0.5
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0
