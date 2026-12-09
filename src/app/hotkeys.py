"""Global hotkeys with pynput, including the panic key."""

import logging
from collections.abc import Callable

from pynput import keyboard

log = logging.getLogger(__name__)


class HotkeyManager:
    """Listens to the global keyboard and fires callbacks per key combination.

    The panic key always responds; the other hotkeys ignore injected events so
    keys sent by the assistant itself can never start a solver.
    """

    def __init__(self, panic_keys: str, on_panic: Callable[[], None]) -> None:
        self._hotkeys: list[tuple[keyboard.HotKey, bool]] = []  # (hotkey, accepts injected)
        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self.add(panic_keys, on_panic, allow_injected=True)

    def add(self, keys: str, callback: Callable[[], None], allow_injected: bool = False) -> None:
        """Register a combination in pynput format, e.g. "<f8>" or "<ctrl>+<shift>+1"."""
        hotkey = keyboard.HotKey(keyboard.HotKey.parse(keys), _safe(callback, keys))
        self._hotkeys.append((hotkey, allow_injected))

    def start(self) -> None:
        self._listener.start()
        self._listener.wait()

    def stop(self) -> None:
        self._listener.stop()

    def _on_press(self, key: keyboard.Key | keyboard.KeyCode | None, injected: bool) -> None:
        if key is None:
            return
        key = self._listener.canonical(key)
        for hotkey, allow_injected in self._hotkeys:
            if allow_injected or not injected:
                hotkey.press(key)

    def _on_release(self, key: keyboard.Key | keyboard.KeyCode | None, injected: bool) -> None:
        if key is None:
            return
        key = self._listener.canonical(key)
        for hotkey, _ in self._hotkeys:
            hotkey.release(key)


def _safe(callback: Callable[[], None], keys: str) -> Callable[[], None]:
    """An exception inside a pynput callback kills the listener (and the panic key with it)."""

    def wrapper() -> None:
        try:
            callback()
        except Exception:
            log.exception("Error in the callback for hotkey %s", keys)

    return wrapper
