"""Simulated clicks and keys with pydirectinput, always under the stop signal."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pydirectinput

from app.safety import StopSignal

MOUSE_BUTTONS = ("left", "right", "middle")


class NotForegroundError(RuntimeError):
    """Roblox is no longer the active window; nothing is sent."""


class InputController:
    """Sends mouse/keyboard input to the active window.

    Before every action it checks the stop signal and that Roblox is still in front;
    it tracks what it leaves pressed so everything can be released on stop.
    """

    def __init__(
        self,
        settings: dict[str, Any],
        stop: StopSignal,
        foreground_check: Callable[[], bool] | None = None,
    ) -> None:
        self._settings = settings
        self._stop = stop
        self._foreground_check = foreground_check
        self._held_keys: set[str] = set()
        self._held_buttons: set[str] = set()
        self._lock = threading.Lock()
        pydirectinput.FAILSAFE = bool(settings["failsafe"])

    def set_foreground_check(self, check: Callable[[], bool] | None) -> None:
        self._foreground_check = check

    def move(self, x: int, y: int) -> None:
        """Move the mouse to (x, y) in screen pixels."""
        self._guard()
        pydirectinput.moveTo(int(x), int(y), _pause=False)
        self._stop.wait(self._settings["move_settle_s"])

    def click(self, x: int, y: int, button: str = "left") -> None:
        self.move(x, y)
        self.mouse_down(button)
        try:
            self._stop.wait(self._settings["click_hold_s"])
        finally:
            self.mouse_up(button)

    def mouse_down(self, button: str = "left") -> None:
        _check_button(button)
        self._guard()
        with self._lock:
            pydirectinput.mouseDown(button=button, _pause=False)
            self._held_buttons.add(button)

    def mouse_up(self, button: str = "left") -> None:
        """Release a button; skips the stop check so it can always release."""
        _check_button(button)
        with self._lock, _failsafe_disabled():
            pydirectinput.mouseUp(button=button, _pause=False)
            self._held_buttons.discard(button)

    def press(self, key: str) -> None:
        self.hold(key, self._settings["key_hold_s"])

    def hold(self, key: str, seconds: float) -> None:
        """Hold a key for `seconds`; it is released even if a stop interrupts."""
        self.key_down(key)
        try:
            self._stop.wait(seconds)
        finally:
            self.key_up(key)

    def key_down(self, key: str) -> None:
        _check_key(key)
        self._guard()
        with self._lock:
            pydirectinput.keyDown(key, _pause=False)
            self._held_keys.add(key)

    def key_up(self, key: str) -> None:
        """Release a key; skips the stop check so it can always release."""
        _check_key(key)
        with self._lock, _failsafe_disabled():
            pydirectinput.keyUp(key, _pause=False)
            self._held_keys.discard(key)

    def release_all(self) -> None:
        """Release every key and button the assistant left pressed (safe from any thread)."""
        with self._lock, _failsafe_disabled():
            for key in list(self._held_keys):
                pydirectinput.keyUp(key, _pause=False)
            for button in list(self._held_buttons):
                pydirectinput.mouseUp(button=button, _pause=False)
            self._held_keys.clear()
            self._held_buttons.clear()

    def _guard(self) -> None:
        self._stop.check()
        if (
            self._settings["require_foreground"]
            and self._foreground_check is not None
            and not self._foreground_check()
        ):
            raise NotForegroundError("Roblox is not the active window")


def _check_key(key: str) -> None:
    # pydirectinput silently ignores unknown keys; better to fail loudly
    if pydirectinput.KEYBOARD_MAPPING.get(key) is None:
        raise ValueError(f"Key not supported by pydirectinput: {key!r}")


def _check_button(button: str) -> None:
    if button not in MOUSE_BUTTONS:
        raise ValueError(f"Invalid mouse button: {button!r}")


@contextmanager
def _failsafe_disabled() -> Iterator[None]:
    """pydirectinput's fail-safe also blocks key_up; releasing must always work."""
    previous = pydirectinput.FAILSAFE
    pydirectinput.FAILSAFE = False
    try:
        yield
    finally:
        pydirectinput.FAILSAFE = previous
