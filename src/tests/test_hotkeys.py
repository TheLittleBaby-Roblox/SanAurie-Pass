"""HotkeyManager dispatch, without starting the global keyboard hook."""

from pynput import keyboard

from app.hotkeys import HotkeyManager


def tap(manager: HotkeyManager, *keys, injected: bool = False) -> None:
    for key in keys:
        manager._on_press(key, injected)
    for key in reversed(keys):
        manager._on_release(key, injected)


def test_panic_fires() -> None:
    fired = []
    manager = HotkeyManager("<f12>", lambda: fired.append("panic"))
    tap(manager, keyboard.Key.f12)
    assert fired == ["panic"]


def test_panic_also_accepts_injected_events() -> None:
    fired = []
    manager = HotkeyManager("<f12>", lambda: fired.append("panic"))
    tap(manager, keyboard.Key.f12, injected=True)
    assert fired == ["panic"]


def test_other_hotkeys_ignore_injected_events() -> None:
    fired = []
    manager = HotkeyManager("<f12>", lambda: None)
    manager.add("<f1>", lambda: fired.append("solver"))
    tap(manager, keyboard.Key.f1, injected=True)
    assert fired == []
    tap(manager, keyboard.Key.f1)
    assert fired == ["solver"]


def test_combinations() -> None:
    fired = []
    manager = HotkeyManager("<f12>", lambda: None)
    manager.add("<ctrl>+<f2>", lambda: fired.append("combo"))
    tap(manager, keyboard.Key.f2)
    assert fired == []
    tap(manager, keyboard.Key.ctrl_l, keyboard.Key.f2)
    assert fired == ["combo"]


def test_a_failing_callback_does_not_break_the_listener() -> None:
    fired = []

    def broken() -> None:
        raise RuntimeError("boom")

    manager = HotkeyManager("<f12>", lambda: fired.append("panic"))
    manager.add("<f1>", broken)
    tap(manager, keyboard.Key.f1)
    tap(manager, keyboard.Key.f12)
    assert fired == ["panic"]
