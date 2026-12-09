"""Panel smoke test (Qt offscreen) and the runner without solvers."""

import os

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLabel

from app import __url__, __version__
from app.runner import SolverRunner
from app.safety import StopSignal
from app.ui.panel import Panel, PanelBridge, key_label


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def runner(settings) -> tuple[SolverRunner, list[str]]:
    statuses: list[str] = []
    return SolverRunner(settings, StopSignal(), statuses.append, lambda *_: None), statuses


def test_key_label() -> None:
    assert key_label("<f12>") == "F12"
    assert key_label("<ctrl>+<shift>+1") == "Ctrl+Shift+1"


def test_runner_rejects_unknown_solver(runner) -> None:
    solver_runner, statuses = runner
    assert not solver_runner.start("does-not-exist")
    assert statuses == ["Unknown solver: does-not-exist"]
    assert not solver_runner.busy


def test_runner_lists_solvers_by_category(runner) -> None:
    entries = runner[0].available()
    assert ("atm_hack", "ATM hack", "Heists") in entries


def test_panel_builds_and_shows_status(qapp, settings, runner) -> None:
    bridge = PanelBridge()
    panel = Panel(settings, runner[0], bridge)
    panel.show()
    bridge.status.emit("Hello")
    qapp.processEvents()
    assert panel._status.text() == "Hello"
    panel.toggle_visible()
    assert not panel.isVisible()
    panel.close()


def test_panel_sections_and_hotkeys(qapp, settings, runner) -> None:
    panel = Panel(settings, runner[0], PanelBridge())
    texts = [label.text() for label in panel.findChildren(QLabel)]
    # sections in order, each button with its hotkey on the right
    assert texts.index("HEISTS") < texts.index("ATM hack") < texts.index("SETTINGS")
    assert texts.index("SETTINGS") < texts.index("Calibrate window") < texts.index("Stop")
    for name, key in (("ATM hack", "F1"), ("Calibrate window", "F2"), ("Stop", "F12")):
        assert texts[texts.index(name) + 1] == key
    panel.close()


def test_panel_collapses_to_its_title_bar(qapp, settings, runner) -> None:
    panel = Panel(settings, runner[0], PanelBridge())
    panel.show()
    qapp.processEvents()
    full_height = panel.height()

    panel.toggle_collapsed()
    qapp.processEvents()
    assert panel.collapsed and panel._collapse.toolTip() == "Expand"
    assert panel.height() < full_height / 3
    # on Windows the window kept its old height unless its size is tied to the content
    assert panel.maximumHeight() == panel.height()

    panel.toggle_collapsed()
    qapp.processEvents()
    assert not panel.collapsed and panel._collapse.toolTip() == "Collapse"
    assert panel.height() == full_height
    panel.close()


def test_panel_footer_shows_version_and_opens_repo(qapp, settings, runner, monkeypatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    panel = Panel(settings, runner[0], PanelBridge())
    panel.show()
    qapp.processEvents()
    texts = [label.text() for label in panel.findChildren(QLabel)]
    assert any(text.startswith(f"v{__version__}") for text in texts)

    # a real click on the link, as the user would do it
    link = panel._repo_link
    QTest.mouseClick(link, Qt.MouseButton.LeftButton, pos=QPoint(4, link.height() // 2))
    qapp.processEvents()
    assert opened == [__url__]
    panel.close()


def test_calibrate_hotkey_reaches_the_panel(qapp, settings, runner, calibration, monkeypatch) -> None:
    bridge = PanelBridge()
    panel = Panel(settings, runner[0], bridge)
    monkeypatch.setattr(runner[0], "calibrate", lambda: calibration)  # works with or without Roblox
    bridge.calibrate_requested.emit()
    qapp.processEvents()
    assert panel._status.text().startswith("Roblox: 1920×1080 at (100, 50)")
    panel.close()
