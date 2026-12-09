"""Floating PyQt6 panel: always on top, frameless, semi-transparent and never takes focus."""

from itertools import groupby
from typing import Any

from PyQt6.QtCore import QObject, QPoint, QPointF, QRectF, QSize, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices, QIcon, QMouseEvent, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app import __author__, __url__, __version__
from app.calibration import WindowNotFoundError
from app.runner import SolverRunner
from app.solvers.base import SolverResult

STYLE = """
QFrame#card { background: #1e1f24; border: 1px solid #3a3d46; border-radius: 8px; }
QLabel { color: #e6e6e6; background: transparent; }
QLabel#title { font-weight: 600; }
QLabel#status, QLabel#hint, QLabel#key { color: #a9adb8; }
QLabel#section { color: #7d8290; font-size: 9pt; font-weight: 600; padding-top: 4px; }
QLabel#about { color: #7d8290; font-size: 8pt; }
QFrame#divider { background: #3a3d46; border: none; }
QPushButton {
    background: #2c2f37; color: #e6e6e6; border: 1px solid #3a3d46;
    border-radius: 4px; padding: 6px 8px; text-align: left;
}
QPushButton:hover { background: #363a44; }
QPushButton#stop { background: #7a1f24; border-color: #a3343b; }
QPushButton#stop:hover { background: #8f262c; }
QPushButton#window, QPushButton#close {
    background: transparent; border: none; border-radius: 4px; padding: 0; text-align: center;
}
QPushButton#window:hover { background: #363a44; }
QPushButton#close:hover { background: #c42b1c; }
"""

TITLE = "San Aurie Assistant"
STATUS_LINES = 4
ICON_COLOR = "#e6e6e6"
LINK_COLOR = "#8ab4f8"  # rich-text links ignore the stylesheet, so their color goes inline
ICON_SIZE = 10  # side of the title-bar glyphs, in pixels
WINDOW_BUTTON_SIZE = (28, 22)


class PanelBridge(QObject):
    """Carries events from other threads (pynput, solver) to the Qt thread."""

    status = pyqtSignal(str)
    finished = pyqtSignal(str, object)
    start_requested = pyqtSignal(str)
    calibrate_requested = pyqtSignal()
    toggle_requested = pyqtSignal()


def key_label(keys: str) -> str:
    """'<ctrl>+<f1>' → 'Ctrl+F1', for button labels."""
    names = [part.strip("<>") for part in keys.split("+")]
    return "+".join(name.upper() if len(name) <= 3 else name.capitalize() for name in names)


def window_icon(kind: str) -> QIcon:
    """Title-bar glyph ("collapse" –, "expand" □, "close" ✕) drawn with lines.

    Text characters come from different fonts and never line up; lines share one size,
    one stroke and the same center.
    """
    screen = QApplication.primaryScreen()
    ratio = screen.devicePixelRatio() if screen else 1.0
    pixmap = QPixmap(round(ICON_SIZE * ratio), round(ICON_SIZE * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    pen = QPen(QColor(ICON_COLOR), 1)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    painter.setPen(pen)
    last = ICON_SIZE - 0.5  # half-pixel offsets keep 1 px lines sharp
    if kind == "collapse":
        middle = ICON_SIZE // 2 + 0.5
        painter.drawLine(QPointF(0.5, middle), QPointF(last, middle))
    elif kind == "expand":
        painter.drawRect(QRectF(0.5, 0.5, ICON_SIZE - 1, ICON_SIZE - 1))
    else:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen.setWidthF(1.2)
        painter.setPen(pen)
        painter.drawLine(QPointF(0.5, 0.5), QPointF(last, last))
        painter.drawLine(QPointF(0.5, last), QPointF(last, 0.5))
    painter.end()
    return QIcon(pixmap)


def window_button(kind: str, tooltip: str) -> QPushButton:
    button = QPushButton()
    button.setObjectName("close" if kind == "close" else "window")
    button.setIcon(window_icon(kind))
    button.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
    button.setFixedSize(*WINDOW_BUTTON_SIZE)
    button.setToolTip(tooltip)
    return button


def action_button(text: str, keys: str | None, object_name: str = "") -> QPushButton:
    """A button with its name on the left and its hotkey on the right."""
    button = QPushButton()
    if object_name:
        button.setObjectName(object_name)
    row = QHBoxLayout(button)
    row.setContentsMargins(8, 0, 8, 0)
    name = QLabel(text)
    row.addWidget(name)
    row.addStretch()
    if keys:
        key = QLabel(key_label(keys))
        key.setObjectName("key")
        row.addWidget(key)
    for label in button.findChildren(QLabel):
        label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    button.setMinimumHeight(name.sizeHint().height() + 14)
    return button


def section_label(text: str) -> QLabel:
    label = QLabel(text.upper())
    label.setObjectName("section")
    return label


def link_label(text: str, url: str) -> QLabel:
    """A clickable link; the caller decides what a click does (linkActivated)."""
    label = QLabel(f'<a href="{url}" style="color: {LINK_COLOR}; text-decoration: none;">{text}</a>')
    label.setObjectName("about")
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
    label.setCursor(Qt.CursorShape.PointingHandCursor)
    label.setToolTip(url)
    return label


def about_footer() -> tuple[QFrame, QHBoxLayout, QLabel]:
    """Divider plus a row with the version and author on the left and the repo link on the right."""
    divider = QFrame()
    divider.setObjectName("divider")
    divider.setFixedHeight(1)
    row = QHBoxLayout()
    about = QLabel(f"v{__version__} · {__author__}")
    about.setObjectName("about")
    row.addWidget(about)
    row.addStretch()
    link = link_label("GitHub", __url__)
    row.addWidget(link)
    return divider, row, link


class Panel(QWidget):
    """Lists the solvers by section, plus Calibrate and Stop; collapses to its title bar.

    It never activates, so Roblox keeps the keyboard focus when a button is clicked.
    """

    def __init__(self, settings: dict[str, Any], runner: SolverRunner, bridge: PanelBridge) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self._runner = runner
        self._drag_offset: QPoint | None = None
        hotkeys = settings["hotkeys"]
        panel = settings["panel"]

        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowOpacity(panel["opacity"])
        self.move(*panel["position"])
        self.setStyleSheet(STYLE)

        card = QFrame(self)
        card.setObjectName("card")
        card.setFixedWidth(panel["width"])
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        # the window always takes the size of its content, so collapsing really shrinks it
        outer.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        outer.addWidget(card)
        layout = QVBoxLayout(card)

        # title bar: always visible, also when collapsed
        header = QHBoxLayout()
        title = QLabel(TITLE)
        title.setObjectName("title")
        self._icons = {kind: window_icon(kind) for kind in ("collapse", "expand")}
        self._collapse = window_button("collapse", "Collapse")
        self._collapse.clicked.connect(self.toggle_collapsed)
        close = window_button("close", "Quit")
        close.clicked.connect(QApplication.quit)
        header.setSpacing(2)
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self._collapse)
        header.addWidget(close)
        layout.addLayout(header)

        self._body = QWidget()
        body = QVBoxLayout(self._body)
        body.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._body)

        self._status = QLabel("Ready")
        self._status.setObjectName("status")
        self._status.setWordWrap(True)
        # fixed height: a frameless window cannot grow when a long status wraps
        self._status.setFixedHeight(self._status.fontMetrics().lineSpacing() * STATUS_LINES)
        self._status.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        body.addWidget(self._status)

        # one section per category of solver (from config/puzzles/<name>.yaml)
        solver_keys = hotkeys.get("solvers") or {}
        self.solver_buttons: dict[str, QPushButton] = {}
        available = runner.available()
        if not available:
            body.addWidget(QLabel("No solvers yet"))
        for category, entries in groupby(available, key=lambda e: e.category):
            body.addWidget(section_label(category))
            for entry in entries:
                button = action_button(entry.display_name, solver_keys.get(entry.name))
                button.clicked.connect(lambda _checked=False, name=entry.name: self.start_solver(name))
                body.addWidget(button)
                self.solver_buttons[entry.name] = button

        body.addWidget(section_label("Settings"))
        calibrate = action_button("Calibrate window", hotkeys.get("calibrate"))
        calibrate.clicked.connect(self.calibrate)
        body.addWidget(calibrate)
        stop = action_button("Stop", hotkeys["panic"], "stop")
        stop.clicked.connect(self.stop)
        body.addWidget(stop)

        hint = QLabel(f"{key_label(hotkeys['toggle_panel'])}: show/hide panel")
        hint.setObjectName("hint")
        body.addWidget(hint)

        divider, about_row, self._repo_link = about_footer()
        self._repo_link.linkActivated.connect(self.open_link)
        body.addWidget(divider)
        body.addLayout(about_row)

        bridge.status.connect(self.set_status)
        bridge.finished.connect(self._on_finished)
        bridge.start_requested.connect(self.start_solver)
        bridge.calibrate_requested.connect(self.calibrate)
        bridge.toggle_requested.connect(self.toggle_visible)

    @property
    def collapsed(self) -> bool:
        return self._body.isHidden()

    def set_status(self, text: str) -> None:
        self._status.setText(text)
        self._status.setToolTip(text)  # the full text if it does not fit

    def start_solver(self, name: str) -> None:
        self._runner.start(name)

    def stop(self) -> None:
        self._runner.stop()
        self.set_status("Stopped")

    def calibrate(self) -> None:
        try:
            calibration = self._runner.calibrate()
        except WindowNotFoundError as error:
            self.set_status(str(error))
            return
        w = calibration.window
        self.set_status(
            f"Roblox: {w.width}×{w.height} at ({w.left}, {w.top}), "
            f"scale {calibration.scale_x:.2f}×{calibration.scale_y:.2f}"
        )

    def toggle_collapsed(self) -> None:
        """Shrink the panel to its title bar ("–"), or open it again ("□")."""
        collapse = not self.collapsed
        self._body.setVisible(not collapse)
        self._collapse.setIcon(self._icons["expand" if collapse else "collapse"])
        self._collapse.setToolTip("Expand" if collapse else "Collapse")

    def toggle_visible(self) -> None:
        self.setVisible(not self.isVisible())

    def open_link(self, url: str) -> None:
        """Open a footer link in the default browser."""
        QDesktopServices.openUrl(QUrl(url))

    def _on_finished(self, name: str, result: SolverResult) -> None:
        self.set_status(f"{name}: {result.summary()}")

    # Frameless window: drag it from anywhere that is not a button

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None
