"""Finds the Roblox window and converts config coordinates to screen coordinates."""

import ctypes
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any

from app.capture import Region

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.FindWindowW.restype = wintypes.HWND
_user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
_user32.GetForegroundWindow.restype = wintypes.HWND

# DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
_SM_CXSCREEN, _SM_CYSCREEN = 0, 1


class WindowNotFoundError(RuntimeError):
    """The Roblox window was not found or is minimized."""


@dataclass(frozen=True)
class WindowInfo:
    """Client area of the window (no borders or title bar), in screen pixels."""

    hwnd: int
    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True)
class Calibration:
    """Found window and its scale relative to the config's base resolution."""

    window: WindowInfo
    scale_x: float
    scale_y: float

    def to_screen(self, x: float, y: float) -> tuple[int, int]:
        """Point in base coordinates (relative to the client area) → screen."""
        return (
            self.window.left + round(x * self.scale_x),
            self.window.top + round(y * self.scale_y),
        )

    def region_to_screen(self, region: Region) -> Region:
        """Region in base coordinates → screen region ready to capture."""
        left, top = self.to_screen(region.left, region.top)
        return Region(
            left,
            top,
            max(1, round(region.width * self.scale_x)),
            max(1, round(region.height * self.scale_y)),
        )

    def client_region(self) -> Region:
        """The whole client area of the window."""
        w = self.window
        return Region(w.left, w.top, w.width, w.height)


def enable_dpi_awareness() -> None:
    """Work in physical pixels so mss, the window API and the mouse agree.

    If the process already set its DPI mode (Qt and mss do), the call fails harmlessly.
    """
    try:
        _user32.SetProcessDpiAwarenessContext(_PER_MONITOR_AWARE_V2)
    except AttributeError:  # older Windows
        _user32.SetProcessDPIAware()


def find_window(title: str) -> WindowInfo:
    """Find the window by exact title and return its client area on screen."""
    enable_dpi_awareness()
    hwnd = _user32.FindWindowW(None, title)
    if not hwnd:
        raise WindowNotFoundError(f"No window titled {title!r} was found")
    if _user32.IsIconic(hwnd):
        raise WindowNotFoundError(f"The {title!r} window is minimized")

    rect = wintypes.RECT()
    _user32.GetClientRect(hwnd, ctypes.byref(rect))
    origin = wintypes.POINT(0, 0)
    _user32.ClientToScreen(hwnd, ctypes.byref(origin))
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width <= 0 or height <= 0:
        raise WindowNotFoundError(f"The {title!r} window has no visible area")
    return WindowInfo(int(hwnd), origin.x, origin.y, width, height)


def calibrate(window_settings: dict[str, Any]) -> Calibration:
    """Find the Roblox window and compute its scale relative to the base resolution."""
    window = find_window(window_settings["title"])
    base_w, base_h = window_settings["base_resolution"]
    return Calibration(window, window.width / base_w, window.height / base_h)


def is_on_primary_monitor(window: WindowInfo) -> bool:
    """pydirectinput only maps absolute coordinates on the primary monitor."""
    screen_w = _user32.GetSystemMetrics(_SM_CXSCREEN)
    screen_h = _user32.GetSystemMetrics(_SM_CYSCREEN)
    return (
        window.left >= 0
        and window.top >= 0
        and window.left + window.width <= screen_w
        and window.top + window.height <= screen_h
    )


def is_foreground(hwnd: int) -> bool:
    """True if the window is the one receiving keyboard and mouse input right now."""
    return _user32.GetForegroundWindow() == hwnd


def focus_window(hwnd: int, settle_s: float) -> bool:
    """Try to bring the window to the front; return whether it worked."""
    _user32.SetForegroundWindow(hwnd)
    time.sleep(settle_s)
    return is_foreground(hwnd)
