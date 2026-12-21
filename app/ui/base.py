"""Shared page scaffolding: a viewer, a side panel and a status line."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QProgressBar, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

from ..config import MESH_FILTER
from ..core.mesh_io import MeshLoadError, load_mesh
from ..core.model import Mesh
from ..utils.i18n import t
from ..utils.logger import get_logger
from .viewer import Viewer

__all__ = ["BasePage"]

log = get_logger("page")


class BasePage(QWidget):
    """Left control panel, right 3D view, bottom status strip."""

    status_message = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.viewer = Viewer(self)
        self.mesh: Mesh | None = None
        self.source_path: Path | None = None

        self.panel = QWidget(self)
        self.panel_layout = QVBoxLayout(self.panel)
        self.panel_layout.setContentsMargins(16, 16, 16, 16)
        self.panel_layout.setSpacing(10)
        self.panel.setFixedWidth(320)
        self.panel.setObjectName("sidePanel")

        self.panel_scroll = QScrollArea(self)
        self.panel_scroll.setObjectName("sidePanelScroll")
        self.panel_scroll.setFrameShape(QFrame.NoFrame)
        self.panel_scroll.setWidgetResizable(True)
        self.panel_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.panel_scroll.setWidget(self.panel)
        self.panel_scroll.setFixedWidth(320)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self.panel_scroll)
        body.addWidget(self.viewer, 1)

        self.status_label = QLabel(t("status.ready"))
        self.status_label.setObjectName("statusLabel")
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(160)
        self.progress.hide()

        footer = QFrame()
        footer.setObjectName("footer")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(16, 6, 16, 6)
        footer_layout.addWidget(self.status_label, 1)
        footer_layout.addWidget(self.progress)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addLayout(body, 1)
        root.addWidget(footer)

    # ----------------------------------------------------------------- helpers
    def set_status(self, text: str) -> None:
        self.status_label.setText(text)
        self.status_message.emit(text)

    def set_busy(self, busy: bool) -> None:
        self.progress.setVisible(busy)
        self.setEnabled(not busy)

    def fail(self, message: str) -> None:
        self.set_busy(False)
        self.set_status(f"⚠  {message}")
        log.warning("page error: %s", message)

    def add_heading(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("heading")
        self.panel_layout.addWidget(label)
        return label

    def add_separator(self) -> None:
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setObjectName("separator")
        self.panel_layout.addWidget(line)

    def add_stretch(self) -> None:
        self.panel_layout.addStretch(1)

    def primary_button(self, text: str) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName("primary")
        button.setCursor(Qt.PointingHandCursor)
        return button

    def load_path(self, path: str | Path) -> Mesh | None:
        """Load a file into ``self.mesh`` and show it, or report why not."""
        try:
            mesh = load_mesh(path)
        except MeshLoadError as exc:
            self.fail(str(exc))
            return None
        except Exception as exc:            # never let a bad file kill the app
            log.exception("unexpected load failure")
            self.fail(f"{type(exc).__name__}: {exc}")
            return None

        self.mesh = mesh
        self.source_path = Path(path)
        self.viewer.clear()
        self.viewer.show_mesh(mesh)
        self.set_status(t("status.loaded", name=Path(path).name,
                          verts=mesh.n_vertices, faces=mesh.n_faces))
        return mesh

    def ask_open(self, caption: str | None = None) -> Path | None:
        start = str(self.source_path.parent) if self.source_path else ""
        filename, _ = QFileDialog.getOpenFileName(
            self, caption or t("btn.load"), start, MESH_FILTER)
        return Path(filename) if filename else None
