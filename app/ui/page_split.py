"""İş Ayır — cut a design along an adjustable plane into two closed parts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (QDoubleSpinBox, QFileDialog, QLabel,
                               QPushButton, QWidget)

from ..core.mesh_io import save_mesh
from ..core.model import Mesh
from ..core.naming import split_names
from ..core.split import plane_frame, split_mesh
from ..utils.i18n import t
from ..utils.logger import get_logger
from ..workers import run_task
from .base import BasePage

__all__ = ["SplitPage"]

log = get_logger("page.split")


class SplitPage(BasePage):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.parts: tuple[Mesh, Mesh] | None = None
        self._extent = 40.0

        self.add_heading(t("split.title"))
        self.btn_load = self.primary_button(t("btn.load_design"))
        self.btn_load.clicked.connect(self._choose_file)
        self.panel_layout.addWidget(self.btn_load)

        self.file_label = QLabel(t("kole.no_file"))
        self.file_label.setWordWrap(True)
        self.file_label.setObjectName("muted")
        self.panel_layout.addWidget(self.file_label)

        self.add_separator()
        self.add_heading(t("split.plane"))

        self.panel_layout.addWidget(QLabel(t("split.position")))
        self.spin_position = QDoubleSpinBox()
        self.spin_position.setRange(-100.0, 100.0)
        self.spin_position.setDecimals(2)
        self.spin_position.setSingleStep(0.1)
        self.spin_position.setSuffix(" mm")
        self.spin_position.valueChanged.connect(self._draw_plane)
        self.panel_layout.addWidget(self.spin_position)

        self.panel_layout.addWidget(QLabel(t("split.angle")))
        self.spin_angle = QDoubleSpinBox()
        self.spin_angle.setRange(-90.0, 90.0)
        self.spin_angle.setDecimals(1)
        self.spin_angle.setSingleStep(5.0)
        self.spin_angle.setSuffix(" °")
        self.spin_angle.valueChanged.connect(self._draw_plane)
        self.panel_layout.addWidget(self.spin_angle)

        self.hint = QLabel(t("split.hint"))
        self.hint.setWordWrap(True)
        self.hint.setObjectName("muted")
        self.panel_layout.addWidget(self.hint)

        self.add_separator()
        self.btn_preview = QPushButton(t("split.preview"))
        self.btn_preview.setEnabled(False)
        self.btn_preview.clicked.connect(self._preview)
        self.panel_layout.addWidget(self.btn_preview)

        self.btn_save = self.primary_button(t("split.split_save"))
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._split_and_save)
        self.panel_layout.addWidget(self.btn_save)

        self.add_stretch()

    # ------------------------------------------------------------------ state
    def _choose_file(self) -> None:
        path = self.ask_open(t("btn.load_design"))
        if path is None:
            return
        if self.load_path(path) is None:
            return
        self.parts = None
        self.file_label.setText(path.name)
        self._extent = float(np.linalg.norm(self.mesh.extent())) * 1.6
        self.spin_position.setRange(-self._extent, self._extent)
        self.spin_position.setValue(0.0)
        self.spin_angle.setValue(0.0)
        self.btn_preview.setEnabled(True)
        self.btn_save.setEnabled(True)
        self._draw_plane()
        self.set_status(t("split.ready"))

    def _plane(self) -> tuple[np.ndarray, np.ndarray]:
        return plane_frame(self.mesh.V, position=self.spin_position.value(),
                           angle_deg=self.spin_angle.value())

    def _draw_plane(self) -> None:
        if self.mesh is None:
            return
        origin, normal = self._plane()
        self.viewer.remove("plane")
        self.viewer.show_plane(origin, normal, size=self._extent)

    # ------------------------------------------------------------------ split
    def _preview(self) -> None:
        if self.mesh is None:
            return
        mesh = self.mesh
        origin, normal = self._plane()
        self.set_busy(True)
        self.set_status(t("split.working"))

        run_task(lambda: split_mesh(mesh.V, mesh.F, origin, normal),
                 on_done=self._preview_done, on_error=self.fail)

    def _preview_done(self, result) -> None:
        self.set_busy(False)
        (V1, F1), (V2, F2) = result
        self.viewer.clear()
        self.viewer.show_mesh(Mesh(V1, F1), name="part1", color="#4b8ce0")
        self.viewer.show_mesh(Mesh(V2, F2), name="part2", color="#e0a04b",
                              reset=False)
        self._draw_plane()
        self.set_status(t("split.preview_done", a=len(F1), b=len(F2)))

    def _split_and_save(self) -> None:
        if self.mesh is None or self.source_path is None:
            return
        mesh = self.mesh
        origin, normal = self._plane()
        self.set_busy(True)
        self.set_status(t("split.working"))

        def job():
            (V1, F1), (V2, F2) = split_mesh(mesh.V, mesh.F, origin, normal)
            return Mesh(V1, F1), Mesh(V2, F2)

        run_task(job, on_done=self._save_parts, on_error=self.fail)

    def _save_parts(self, result) -> None:
        part1, part2 = result
        self.parts = result
        self.set_busy(False)

        directory = QFileDialog.getExistingDirectory(
            self, t("split.choose_folder"), str(self.source_path.parent))
        if not directory:
            self.set_status(t("split.cancelled"))
            return

        first, second = split_names()
        try:
            p1 = save_mesh(Path(directory) / first, part1)
            p2 = save_mesh(Path(directory) / second, part2)
        except Exception as exc:
            log.exception("split save failed")
            self.fail(f"{t('err.save')}: {exc}")
            return
        self.set_status(t("status.saved_two", a=p1.name, b=p2.name))
