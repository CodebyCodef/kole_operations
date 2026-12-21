"""Kapanış Bulma — align the two jaws and mark the contact points."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QFileDialog, QLabel, QPushButton, QWidget

from ..core.geometry import vertex_normals
from ..core.mesh_io import save_mesh
from ..core.model import Mesh
from ..core.occlusion import align_jaws, contacts
from ..utils.i18n import t
from ..utils.logger import get_logger
from ..workers import run_task
from .base import BasePage

__all__ = ["OcclusionPage", "mark_contacts"]

log = get_logger("page.occlusion")

CONTACT_RGB = np.array([214, 69, 69], np.uint8)
BASE_RGB = np.array([232, 217, 192], np.uint8)


class OcclusionPage(BasePage):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.upper: Mesh | None = None
        self.lower: Mesh | None = None
        self.upper_path = None
        self.lower_path = None
        self.aligned: Mesh | None = None
        self.hit: np.ndarray | None = None

        self.add_heading(t("occ.title"))
        self.btn_upper = self.primary_button(t("occ.load_upper"))
        self.btn_upper.clicked.connect(self._choose_upper)
        self.panel_layout.addWidget(self.btn_upper)
        self.lbl_upper = QLabel(t("occ.none"))
        self.lbl_upper.setObjectName("muted")
        self.lbl_upper.setWordWrap(True)
        self.panel_layout.addWidget(self.lbl_upper)

        self.btn_lower = self.primary_button(t("occ.load_lower"))
        self.btn_lower.clicked.connect(self._choose_lower)
        self.panel_layout.addWidget(self.btn_lower)
        self.lbl_lower = QLabel(t("occ.none"))
        self.lbl_lower.setObjectName("muted")
        self.lbl_lower.setWordWrap(True)
        self.panel_layout.addWidget(self.lbl_lower)

        self.add_separator()

        self.btn_find = self.primary_button(t("occ.find"))
        self.btn_find.setEnabled(False)
        self.btn_find.clicked.connect(self._find)
        self.panel_layout.addWidget(self.btn_find)

        self.confidence = QLabel("")
        self.confidence.setObjectName("muted")
        self.confidence.setWordWrap(True)
        self.panel_layout.addWidget(self.confidence)

        self.btn_save = QPushButton(t("occ.save"))
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._save)
        self.panel_layout.addWidget(self.btn_save)

        self.add_stretch()

    # ------------------------------------------------------------------ input
    def _choose_upper(self) -> None:
        path = self._ask()
        if path is None:
            return
        mesh = _load(path, self)
        if mesh is None:
            return
        self.upper, self.upper_path = mesh, path
        self.lbl_upper.setText(path.name)
        self._show_upper()
        self._update_ready()

    def _choose_lower(self) -> None:
        path = self._ask()
        if path is None:
            return
        mesh = _load(path, self)
        if mesh is None:
            return
        self.lower, self.lower_path = mesh, path
        self.lbl_lower.setText(path.name)
        self.viewer.show_mesh(mesh, name="lower", color="#b9c4d2",
                              opacity=0.75, reset=False)
        self._update_ready()

    def _ask(self):
        return self.ask_open(t("occ.load_scan"))

    def _show_upper(self) -> None:
        if self.upper is None:
            return
        self.viewer.remove("upper")
        self.viewer.show_mesh(self.aligned or self.upper, name="upper",
                              color="#e8d9c0")

    def _update_ready(self) -> None:
        self.btn_find.setEnabled(self.upper is not None and self.lower is not None)

    # ------------------------------------------------------------------- find
    def _find(self) -> None:
        if self.upper is None or self.lower is None:
            return
        upper, lower = self.upper, self.lower
        self.set_busy(True)
        self.set_status(t("occ.searching"))

        def job():
            T, fitness, rmse = align_jaws(upper.V, lower.V)
            V = upper.V @ T[:3, :3].T + T[:3, 3]
            return Mesh(V, upper.F, upper.colors), fitness, rmse

        run_task(job, on_done=self._found, on_error=self.fail)

    def _found(self, result) -> None:
        mesh, fitness, rmse = result
        self.set_busy(False)

        if fitness < 0.5:
            self.aligned = None
            self.hit = None
            self.confidence.setText(t("occ.not_found"))
            self.set_status(t("occ.not_found"))
            return

        self.aligned = mesh
        lower = self.lower
        hit, _ = contacts(mesh.V, vertex_normals(mesh.V, mesh.F),
                          lower.V, vertex_normals(lower.V, lower.F))
        self.hit = hit
        scalars = np.where(hit, 1.0, 0.0)

        self.viewer.clear()
        self.viewer.show_mesh(lower, name="lower", color="#b9c4d2", opacity=0.6)
        self.viewer.show_mesh(mesh, name="upper", color="#e8d9c0", reset=False,
                              scalars=scalars, cmap="coolwarm")
        n = int(hit.sum())
        self.confidence.setText(t("occ.confidence", value=f"{fitness * 100:.1f}",
                                  rmse=f"{rmse:.3f}", n=n))
        self.btn_save.setEnabled(True)
        self.set_status(t("occ.found", n=n))

    # ------------------------------------------------------------------- save
    def _save(self) -> None:
        if self.aligned is None or self.lower_path is None:
            return
        default = str(self.lower_path.with_name(
            f"{self.lower_path.stem}_kapanis.stl"))
        filename, _ = QFileDialog.getSaveFileName(
            self, t("occ.save"), default, "STL (*.stl);;PLY (*.ply)")
        if not filename:
            return
        try:
            path = save_mesh(filename, mark_contacts(self.aligned, self.hit))
        except Exception as exc:
            log.exception("save failed")
            self.fail(f"{t('err.save')}: {exc}")
            return
        self.set_status(t("status.saved", name=path.name))


def mark_contacts(mesh: Mesh, hit: np.ndarray | None) -> Mesh:
    """Return a copy of ``mesh`` with contact vertices painted red.

    Saving the unmarked jaw would make the exported file indistinguishable from
    the input. The colour is the deliverable: it is what the lab looks at.
    """
    colours = np.tile(BASE_RGB, (mesh.n_vertices, 1))
    if hit is not None and len(hit) == mesh.n_vertices:
        colours[np.asarray(hit, bool)] = CONTACT_RGB
    return Mesh(mesh.V, mesh.F, colours)


def _load(path, page: BasePage) -> Mesh | None:
    """Load a jaw without disturbing the page's own ``mesh`` bookkeeping."""
    try:
        from ..core.mesh_io import load_mesh
        return load_mesh(path)
    except Exception as exc:
        page.fail(str(exc))
        return None
