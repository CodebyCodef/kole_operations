"""STL Tamir — inspect and repair a scan before it goes to the lab."""

from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QFileDialog, QLabel, QPlainTextEdit,
                               QPushButton, QWidget)

from ..core.model import Mesh
from ..core.repair import inspect_mesh, repair_mesh
from ..utils.i18n import t
from ..utils.logger import get_logger
from ..workers import run_task
from .base import BasePage

__all__ = ["RepairPage"]

log = get_logger("page.repair")


class RepairPage(BasePage):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.repaired: Mesh | None = None

        self.add_heading(t("repair.title"))
        self.btn_load = self.primary_button(t("btn.load_scan"))
        self.btn_load.clicked.connect(self._choose_file)
        self.panel_layout.addWidget(self.btn_load)

        self.file_label = QLabel(t("kole.no_file"))
        self.file_label.setWordWrap(True)
        self.file_label.setObjectName("muted")
        self.panel_layout.addWidget(self.file_label)

        self.chk_large = QCheckBox(t("repair.close_large"))
        self.chk_large.setChecked(False)
        self.chk_self = QCheckBox(t("repair.self_intersections"))
        self.panel_layout.addWidget(self.chk_large)
        self.panel_layout.addWidget(self.chk_self)

        self.add_separator()

        self.btn_inspect = QPushButton(t("repair.inspect"))
        self.btn_inspect.setEnabled(False)
        self.btn_inspect.clicked.connect(self._inspect)
        self.panel_layout.addWidget(self.btn_inspect)

        self.btn_repair = self.primary_button(t("repair.repair"))
        self.btn_repair.setEnabled(False)
        self.btn_repair.clicked.connect(self._repair)
        self.panel_layout.addWidget(self.btn_repair)

        self.btn_save = QPushButton(t("btn.save"))
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._save)
        self.panel_layout.addWidget(self.btn_save)

        self.add_separator()
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setFixedHeight(150)
        self.report.setObjectName("report")
        self.panel_layout.addWidget(self.report)

        self.add_stretch()

    def _choose_file(self) -> None:
        path = self.ask_open(t("btn.load_scan"))
        if path is None:
            return
        if self.load_path(path) is None:
            return
        self.repaired = None
        self.btn_save.setEnabled(False)
        self.file_label.setText(path.name)
        self.btn_inspect.setEnabled(True)
        self.btn_repair.setEnabled(True)
        self.report.clear()
        self.set_status(t("repair.loaded"))

    def _inspect(self) -> None:
        if self.mesh is None:
            return
        mesh = self.mesh
        slow = self.chk_self.isChecked()
        self.set_busy(True)
        self.set_status(t("repair.inspecting"))
        run_task(lambda: inspect_mesh(mesh.V, mesh.F,
                                      count_self_intersections=slow),
                 on_done=self._show_report, on_error=self.fail)

    def _show_report(self, report) -> None:
        self.set_busy(False)
        self.report.setPlainText(report.summary() + "\n\n" + _format_report(report))
        self.set_status(report.summary())

    def _repair(self) -> None:
        if self.mesh is None:
            return
        mesh = self.mesh
        large = self.chk_large.isChecked()
        self_int = self.chk_self.isChecked()
        self.set_busy(True)
        self.set_status(t("repair.repairing"))

        def job():
            V, F, report = repair_mesh(mesh.V, mesh.F,
                                       close_large_holes=large,
                                       fix_self_intersections=self_int)
            return Mesh(V, F, None), report

        run_task(job, on_done=self._repair_done, on_error=self.fail)

    def _repair_done(self, result) -> None:
        mesh, report = result
        self.set_busy(False)
        self.repaired = mesh
        self.viewer.show_mesh(mesh, name="repaired")
        self.report.setPlainText(report.summary() + "\n\n" + _format_report(report))
        self.btn_save.setEnabled(True)
        self.set_status(report.summary())

    def _save(self) -> None:
        if self.repaired is None or self.source_path is None:
            return
        default = str(self.source_path.with_name(
            f"{self.source_path.stem}_tamir.stl"))
        filename, _ = QFileDialog.getSaveFileName(
            self, t("btn.save"), default, "STL (*.stl);;PLY (*.ply)")
        if not filename:
            return
        from ..core.mesh_io import save_mesh
        try:
            path = save_mesh(filename, self.repaired)
        except Exception as exc:
            log.exception("save failed")
            self.fail(f"{t('err.save')}: {exc}")
            return
        self.set_status(t("status.saved", name=path.name))


def _format_report(report) -> str:
    return "\n".join([
        f"{t('repair.boundary_edges'):<26} {report.boundary_edges}",
        f"{t('repair.holes'):<26} {report.holes}",
        f"{t('repair.non_manifold'):<26} {report.non_manifold_edges}",
        f"{t('repair.self_intersections_count'):<26} {report.self_intersections}",
        f"{t('repair.two_manifold'):<26} {'✓' if report.is_two_manifold else '✗'}",
    ])
