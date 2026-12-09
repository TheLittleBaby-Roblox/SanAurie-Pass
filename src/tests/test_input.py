"""InputController: stop signal, foreground check and releasing keys, with pydirectinput mocked."""

import threading
import time

import pydirectinput
import pytest

from app.input import InputController, NotForegroundError
from app.safety import StopRequested, StopSignal


@pytest.fixture
def sent(monkeypatch) -> list[tuple]:
    """Replace pydirectinput's senders with a list of the calls."""
    calls: list[tuple] = []
    monkeypatch.setattr(pydirectinput, "FAILSAFE", pydirectinput.FAILSAFE)  # restored afterwards
    monkeypatch.setattr(pydirectinput, "moveTo", lambda x, y, _pause=True: calls.append(("move", x, y)))
    monkeypatch.setattr(pydirectinput, "mouseDown", lambda button="left", _pause=True: calls.append(("down", button)))
    monkeypatch.setattr(pydirectinput, "mouseUp", lambda button="left", _pause=True: calls.append(("up", button)))
    monkeypatch.setattr(pydirectinput, "keyDown", lambda key, _pause=True: calls.append(("key_down", key)))
    monkeypatch.setattr(pydirectinput, "keyUp", lambda key, _pause=True: calls.append(("key_up", key)))
    return calls


@pytest.fixture
def stop() -> StopSignal:
    return StopSignal()


@pytest.fixture
def controller(settings, stop, sent) -> InputController:
    return InputController(settings["input"], stop, foreground_check=lambda: True)


def test_click_moves_presses_and_releases(controller, sent) -> None:
    controller.click(300, 200)
    assert sent == [("move", 300, 200), ("down", "left"), ("up", "left")]


def test_nothing_is_sent_after_stop(controller, stop, sent) -> None:
    stop.trigger()
    with pytest.raises(StopRequested):
        controller.click(1, 1)
    with pytest.raises(StopRequested):
        controller.press("e")
    assert sent == []


def test_nothing_is_sent_without_focus(settings, stop, sent) -> None:
    controller = InputController(settings["input"], stop, foreground_check=lambda: False)
    with pytest.raises(NotForegroundError):
        controller.press("e")
    assert sent == []


def test_focus_check_can_be_disabled(settings, stop, sent) -> None:
    controller = InputController(
        {**settings["input"], "require_foreground": False}, stop, foreground_check=lambda: False
    )
    controller.press("e")
    assert sent == [("key_down", "e"), ("key_up", "e")]


def test_stop_during_hold_releases_the_key(controller, stop, sent) -> None:
    threading.Timer(0.05, stop.trigger).start()
    start = time.perf_counter()
    with pytest.raises(StopRequested):
        controller.hold("w", 5.0)
    assert time.perf_counter() - start < 1.0
    assert sent == [("key_down", "w"), ("key_up", "w")]


def test_release_all_releases_what_is_held(controller, stop, sent) -> None:
    controller.key_down("w")
    controller.mouse_down("right")
    stop.trigger()  # releasing must still work after a stop
    controller.release_all()
    assert ("key_up", "w") in sent and ("up", "right") in sent
    sent.clear()
    controller.release_all()
    assert sent == []


def test_release_works_with_failsafe_on(controller, sent) -> None:
    controller.key_down("a")
    controller.release_all()
    assert pydirectinput.FAILSAFE is True  # restored after releasing


def test_rejects_unknown_keys_and_buttons(controller) -> None:
    with pytest.raises(ValueError):
        controller.press("not-a-key")
    with pytest.raises(ValueError):
        controller.mouse_down("side")
