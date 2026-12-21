"""Kole Açma — the five-step margin-opening wizard.

1 load scan -> 2 select teeth on a fixed top-down map -> 3 correct margins ->
4 format/depth -> 5 review and save. The tooth you click is the tooth that is
protected: its outline is the margin curve, so the carve can only ever cut
outside it.

Teeth are detected once per scan (:mod:`app.core.tooth_map`) and shown as
numbered badges on a locked bird's-eye render. Selection is by whole crown:
cutting a tooth is a decision about the tooth, not about where inside it the
pointer happened to land. A numbered grid mirrors the badges so overlapping
teeth are still reachable.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QFileDialog,
                               QGridLayout, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QPushButton, QRadioButton,
                               QSlider, QStackedWidget, QToolButton,
                               QVBoxLayout, QWidget)
from scipy.spatial import cKDTree

from ..config import DEPTH_MAX_MM, DEPTH_MIN_MM
from ..core.carve import carve_sulcus
from ..core.geometry import vertex_normals
from ..core.mesh_io import save_mesh
from ..core.model import Mesh
from ..core.naming import output_name
from ..core.tooth_map import ToothMap, detect_teeth
from ..utils.i18n import current_language, t
from ..utils.logger import get_logger, timed
from ..workers import run_task
from .base import BasePage

__all__ = ["KolePage"]

log = get_logger("page.kole")

APROX_RADIUS_MM = 2.0
APROX_REDUCTION_MM = 0.2

GRID_COLUMNS = 7
STEP_COUNT = 5


class KolePage(BasePage):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.teeth: list[dict] = []
        self.result: Mesh | None = None
        self.showing_result = False
        self.step = 1
        self.number_grid: dict[int, QToolButton] = {}
        self._detecting = False
        self._tooth_map: ToothMap | None = None
        self._axis_cache: np.ndarray | None = None
        self.margin_panel = None
        self._margin_mesh = None
        self._epoch = 0

        self._build_steps()
        self.viewer.surface_picked.connect(self._on_pick)

    # ------------------------------------------------------------------- UI
    def _build_steps(self) -> None:
        self.stack = QStackedWidget(self.panel)
        # The stack shows one step at a time, but the panel must still scroll
        # in a short window; its size hint is the tallest step, and the floor
        # keeps a usable scrollbar even on the sparse first step.
        self.stack.setMinimumHeight(560)
        for _ in range(STEP_COUNT):
            page = QWidget()
            layout = QVBoxLayout(page)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(10)
            self.stack.addWidget(page)
        self.panel_layout.addWidget(self.stack, 1)

        self._build_load_step(self._step_layout(1))
        self._build_selection_step(self._step_layout(2))
        self._build_margin_step(self._step_layout(3))
        self._build_format_step(self._step_layout(4))
        self._build_review_step(self._step_layout(5))

        nav = QWidget()
        nav_layout = QHBoxLayout(nav)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        nav_layout.setSpacing(8)
        self.btn_back = QPushButton(t("kole.back"))
        self.btn_back.clicked.connect(self._previous_step)
        self.btn_next = self.primary_button(t("kole.next"))
        self.btn_next.clicked.connect(self._next_step)
        nav_layout.addWidget(self.btn_back)
        nav_layout.addWidget(self.btn_next, 1)
        self.panel_layout.addWidget(nav)
        self._update_nav()

    def _step_layout(self, step: int) -> QVBoxLayout:
        page = self.stack.widget(step - 1)
        return page.layout()

    @staticmethod
    def _heading(layout: QVBoxLayout, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("heading")
        layout.addWidget(label)
        return label

    @staticmethod
    def _muted(text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setObjectName("muted")
        return label

    def _build_load_step(self, layout: QVBoxLayout) -> None:
        self._heading(layout, t("kole.step1"))
        self.btn_load = self.primary_button(t("btn.load_scan"))
        self.btn_load.clicked.connect(self._choose_file)
        layout.addWidget(self.btn_load)

        self.file_label = self._muted(t("kole.no_file"))
        layout.addWidget(self.file_label)
        layout.addStretch(1)

    def _build_selection_step(self, layout: QVBoxLayout) -> None:
        self._heading(layout, t("kole.step2"))
        layout.addWidget(self._muted(t("kole.select_map_hint")))

        self.btn_all = QPushButton(t("kole.select_all"))
        self.btn_all.clicked.connect(self._select_all)
        self.btn_all.setEnabled(False)
        layout.addWidget(self.btn_all)

        self.btn_none = QPushButton(t("kole.select_none"))
        self.btn_none.clicked.connect(self._select_none)
        self.btn_none.setEnabled(False)
        layout.addWidget(self.btn_none)

        self.btn_rescan = QPushButton(t("kole.rescan"))
        self.btn_rescan.clicked.connect(self._rescan)
        self.btn_rescan.setEnabled(False)
        layout.addWidget(self.btn_rescan)

        grid_label = self._muted(t("kole.number_grid"))
        layout.addWidget(grid_label)
        grid_host = QWidget()
        self._grid = QGridLayout(grid_host)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(4)
        layout.addWidget(grid_host)

        self.tooth_list = QListWidget()
        self.tooth_list.setFixedHeight(110)
        layout.addWidget(self.tooth_list)

        self.btn_remove = QPushButton(t("kole.remove_tooth"))
        self.btn_remove.clicked.connect(self._remove_selected_tooth)
        self.btn_remove.setEnabled(False)
        layout.addWidget(self.btn_remove)
        self.tooth_list.currentRowChanged.connect(
            lambda row: self.btn_remove.setEnabled(row >= 0))
        layout.addStretch(1)

    def _build_margin_step(self, layout: QVBoxLayout) -> None:
        self._heading(layout, t("kole.step3"))
        layout.addWidget(self._muted(t("kole.margin_hint")))
        self.margin_host = QWidget()
        self.margin_host_layout = QVBoxLayout(self.margin_host)
        self.margin_host_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.margin_host)
        layout.addStretch(1)

    def _build_format_step(self, layout: QVBoxLayout) -> None:
        self._heading(layout, t("kole.step4"))

        self.radio_thin = QRadioButton(t("kole.thin"))
        self.radio_normal = QRadioButton(t("kole.normal"))
        self.radio_normal.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self.radio_thin)
        group.addButton(self.radio_normal)
        layout.addWidget(self.radio_thin)
        layout.addWidget(self.radio_normal)

        self.depth_label = QLabel()
        self.depth_slider = QSlider(Qt.Horizontal)
        self.depth_slider.setRange(int(DEPTH_MIN_MM * 10), int(DEPTH_MAX_MM * 10))
        self.depth_slider.setValue(3)
        self.depth_slider.setSingleStep(1)
        self.depth_slider.setPageStep(1)
        self.depth_slider.setTickInterval(1)
        self.depth_slider.setTickPosition(QSlider.TicksBelow)
        self.depth_slider.valueChanged.connect(self._update_depth_label)
        layout.addWidget(self.depth_label)
        layout.addWidget(self.depth_slider)
        self._update_depth_label()

        self.chk_extra = QCheckBox(t("kole.extra_smooth"))
        self.chk_aprox = QCheckBox(t("kole.aprox"))
        layout.addWidget(self.chk_extra)
        layout.addWidget(self.chk_aprox)
        layout.addStretch(1)

    def _build_review_step(self, layout: QVBoxLayout) -> None:
        self._heading(layout, t("kole.step5"))
        self.btn_carve = self.primary_button(t("btn.carve"))
        self.btn_carve.setEnabled(False)
        self.btn_carve.clicked.connect(self._start_carve)
        layout.addWidget(self.btn_carve)

        self.btn_toggle = QPushButton(t("btn.show_result"))
        self.btn_toggle.setEnabled(False)
        self.btn_toggle.clicked.connect(self._toggle_result)
        layout.addWidget(self.btn_toggle)

        self.btn_save = QPushButton(t("btn.save"))
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._save)
        layout.addWidget(self.btn_save)
        layout.addStretch(1)

    # ------------------------------------------------------------------ steps
    def show_step(self, n: int) -> None:
        """Show one of the five steps and keep the viewer in the right mode."""
        n = int(n)
        if not 1 <= n <= STEP_COUNT:
            raise ValueError(f"step must be 1..{STEP_COUNT}")
        if n < self.step and self.showing_result:
            # Going back to depth/selection must put the editable original on
            # screen again. Keep the camera exactly where the user left it.
            self._show_original()
        if n != 3 and self.margin_panel is not None:
            self.margin_panel.viewer.set_margin_mode(False)
            self._hide_margin_overlays()
        if n != 2:
            self.viewer.set_top_view(self._selection_axis(),
                                     self._arch_up(), False)
            self.viewer.set_picking(False)
        self.step = n
        self.stack.setCurrentIndex(n - 1)
        if n == 2:
            self._enter_selection()
        elif n == 3:
            self._ensure_margin_panel()
        self._update_nav()

    def _next_step(self) -> None:
        if self.step >= STEP_COUNT:
            return
        if self.step == 2 and not self.teeth:
            self.set_status(t("kole.no_tooth"))
            return
        self.show_step(self.step + 1)

    def _previous_step(self) -> None:
        if self.step > 1:
            self.show_step(self.step - 1)

    def _update_nav(self) -> None:
        # Back is available on every step that has a predecessor, including
        # the review step after a carve, so the user can return to the depth
        # slider or the tooth selection and carve again.
        self.btn_back.setVisible(self.step >= 2)
        self.btn_next.setVisible(2 <= self.step < STEP_COUNT)
        self.btn_next.setEnabled(bool(self.teeth) if self.step == 2 else True)

    def _enter_selection(self) -> None:
        """Lock the camera to the top-down map and arm whole-tooth picking."""
        self._rebuild_number_grid()
        if self.mesh is None:
            return
        self.viewer.set_top_view(self._selection_axis(), self._arch_up(), True)
        self.viewer.set_picking(bool(self._tooth_map is not None
                                     and len(self._tooth_map)))

    def _selection_axis(self) -> np.ndarray:
        """Occlusal axis: mean crown normal, measured from the scan."""
        if self._axis_cache is not None:
            return self._axis_cache
        fallback = np.array([0.0, 0.0, 1.0])
        if self.mesh is None or self._tooth_map is None or not len(self._tooth_map):
            return fallback
        mask = np.zeros(len(self.mesh.V), bool)
        for tooth in self._tooth_map:
            mask |= tooth.mask
        if not mask.any():
            return fallback
        normals = vertex_normals(self.mesh.V, self.mesh.F)[mask]
        axis = normals.mean(axis=0)
        length = float(np.linalg.norm(axis))
        if length <= 1e-9:
            return fallback
        self._axis_cache = axis / length
        return self._axis_cache

    def _arch_up(self) -> np.ndarray:
        """Horizontal arch direction, perpendicular to the occlusal axis."""
        axis = self._selection_axis()
        if self._tooth_map is None or len(self._tooth_map) < 2:
            return self._perpendicular(axis)
        centres = np.vstack([tooth.center for tooth in self._tooth_map])
        centred = centres - centres.mean(axis=0)
        centred -= np.outer(centred @ axis, axis)
        if float(np.linalg.norm(centred)) <= 1e-9:
            return self._perpendicular(axis)
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        up = vt[0] - float(vt[0] @ axis) * axis
        length = float(np.linalg.norm(up))
        if length <= 1e-9:
            return self._perpendicular(axis)
        return up / length

    @staticmethod
    def _perpendicular(axis: np.ndarray) -> np.ndarray:
        basis = np.eye(3)
        choice = basis[int(np.argmin(np.abs(basis @ axis)))]
        out = np.cross(axis, choice)
        length = float(np.linalg.norm(out))
        if length <= 1e-9:
            return np.array([1.0, 0.0, 0.0])
        return out / length

    # ------------------------------------------------------------ margin step
    def _ensure_margin_panel(self) -> None:
        """Create the editor once per loaded mesh, then keep it in sync."""
        if self.mesh is None or not self.teeth:
            return
        if self.margin_panel is not None and self._margin_mesh is self.mesh:
            active = self.margin_panel._active
            indices = {tooth["index"] for tooth in self.teeth}
            if active not in indices:
                self.margin_panel.set_active(self.teeth[0]["index"])
            return

        self._dispose_margin_panel()
        from .margin_editor import MarginPanel

        panel = MarginPanel(self.teeth, self.mesh, self.viewer)
        panel.changed.connect(self._redraw_overlays)
        panel.accepted.connect(self._margin_accepted)
        panel.cancelled.connect(self._margin_cancelled)
        self.viewer.margin_clicked.connect(panel.handle_surface_click)
        self.margin_host_layout.addWidget(panel)
        self.margin_panel = panel
        self._margin_mesh = self.mesh
        panel.set_active(self.teeth[0]["index"])

    def _dispose_margin_panel(self) -> None:
        if self.margin_panel is not None:
            try:
                self.viewer.margin_clicked.disconnect(
                    self.margin_panel.handle_surface_click)
            except (RuntimeError, TypeError):
                pass
            try:
                self.margin_host_layout.removeWidget(self.margin_panel)
                self.margin_panel.deleteLater()
            finally:
                self.margin_panel = None
                self._margin_mesh = None

    def _hide_margin_overlays(self) -> None:
        self.viewer.remove_matching("handles")
        self.viewer.remove_matching("margin_curve")
        self.viewer.remove_matching("margin_region")

    def _margin_accepted(self) -> None:
        """All selected teeth were confirmed; continue to format/depth."""
        if self.step == 3:
            self.show_step(4)

    def _margin_cancelled(self) -> None:
        """Restore every auto curve/mask (the panel already did) and go back."""
        self._hide_margin_overlays()
        self._redraw_overlays()
        if self.step == 3:
            self.show_step(2)

    # ---------------------------------------------------------- number grid
    def _clear_number_grid(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.number_grid.clear()

    def _rebuild_number_grid(self) -> None:
        self._clear_number_grid()
        if self._tooth_map is None:
            return
        for position, tooth in enumerate(self._tooth_map):
            button = QToolButton()
            button.setText(str(tooth.index))
            button.setCheckable(True)
            button.setMinimumWidth(30)
            button.clicked.connect(
                lambda _checked=False, index=tooth.index: self._toggle_tooth(index))
            self._grid.addWidget(button, position // GRID_COLUMNS,
                                 position % GRID_COLUMNS)
            self.number_grid[tooth.index] = button
        self._sync_number_grid()

    def _sync_number_grid(self) -> None:
        selected = {tooth["index"] for tooth in self.teeth}
        for index, button in self.number_grid.items():
            button.blockSignals(True)
            button.setChecked(index in selected)
            button.blockSignals(False)

    # ------------------------------------------------------------------ load
    def _choose_file(self) -> None:
        path = self.ask_open(t("btn.load_scan"))
        if path is None:
            return
        if self.load_path(path) is None:
            return
        self._reset_case(keep_mesh=True)
        self.file_label.setText(path.name)
        self._detect()

    def _reset_case(self, keep_mesh: bool = False) -> None:
        self._epoch += 1          # invalidate any detection still in flight
        self._detecting = False
        self._tooth_map = None
        self._axis_cache = None
        self.teeth.clear()
        self.tooth_list.clear()
        self._clear_number_grid()
        self._dispose_margin_panel()
        self.result = None
        self.showing_result = False
        self.btn_carve.setEnabled(False)
        self.btn_toggle.setEnabled(False)
        self.btn_save.setEnabled(False)
        self.btn_all.setEnabled(False)
        self.btn_none.setEnabled(False)
        self.btn_rescan.setEnabled(False)
        self.show_step(1)
        if not keep_mesh:
            self.mesh = None
            self.source_path = None
            self.file_label.setText(t("kole.no_file"))
            self.viewer.clear()
            self.viewer.set_picking(False)

    # ------------------------------------------------------------ detection
    def _detect(self) -> None:
        """Find the teeth once per loaded scan, off the UI thread."""
        if self.mesh is None or self._detecting:
            return
        self._epoch += 1
        epoch = self._epoch
        self._detecting = True
        self.teeth.clear()
        self.tooth_list.clear()
        self._clear_number_grid()
        self._axis_cache = None
        self.btn_carve.setEnabled(False)
        self.viewer.remove_matching("badge")
        self.viewer.set_picking(False)
        self.set_busy(True)
        self.set_status(t("kole.detecting"))

        mesh = self.mesh
        run_task(lambda: detect_teeth(mesh.V, mesh.F),
                 on_done=lambda result: self._detect_done(epoch, result),
                 on_error=self._detect_failed)

    def _detect_done(self, epoch: int, tooth_map: ToothMap) -> None:
        if epoch != self._epoch:
            return
        self._detecting = False
        self.set_busy(False)
        self._tooth_map = tooth_map
        self._axis_cache = None
        self.btn_rescan.setEnabled(True)

        if not len(tooth_map):
            self.set_status(t("kole.no_teeth"))
            self.btn_all.setEnabled(False)
            self._redraw_overlays()
            self.show_step(2)
            return

        self._redraw_overlays()
        self.btn_all.setEnabled(True)
        self.show_step(2)
        self.set_status(t("kole.teeth_found", n=len(tooth_map)))

    def _detect_failed(self, message: str) -> None:
        if not self._detecting:
            return
        self._detecting = False
        self.fail(message)
        self.btn_rescan.setEnabled(True)

    def _rescan(self) -> None:
        """Recompute the tooth map — the product's "zor tarama" escape hatch."""
        if self.mesh is None:
            return
        self._reset_case(keep_mesh=True)
        self._detect()

    # ------------------------------------------------------------------ teeth
    def _on_pick(self, point: np.ndarray) -> None:
        if self.mesh is None or self.result is not None or self._detecting:
            return
        if self._tooth_map is None or not len(self._tooth_map):
            self.set_status(t("kole.no_teeth"))
            return
        index = self._tooth_map.pick(np.asarray(point, np.float64))
        if index is None:
            self.set_status(t("kole.pick_miss"))
            return
        self._toggle_tooth(index)

    def _tooth_entry(self, picked) -> dict:
        """One selected tooth: the single source of truth for the carve."""
        return {
            "index": int(picked.index),
            "mask": picked.mask,
            "curve": picked.curve,
            "controls": None,
            "auto_curve": np.array(picked.curve, copy=True),
            "auto_mask": np.array(picked.mask, copy=True),
            "center": np.array(picked.center, copy=True),
        }

    def _toggle_tooth(self, index: int) -> None:
        """Select the whole tooth, or deselect it if it is already selected.

        O(1) in the click position: no region growing, no worker, no radius.
        """
        for row, tooth in enumerate(self.teeth):
            if tooth["index"] == index:
                self.teeth.pop(row)
                self._after_selection_change()
                return
        if self._tooth_map is None:
            return
        picked = self._tooth_map.by_index(index)
        if picked is None:
            return
        self.teeth.append(self._tooth_entry(picked))
        self.teeth.sort(key=lambda item: item["index"])
        self._after_selection_change()

    def _select_all(self) -> None:
        if self._tooth_map is None or not len(self._tooth_map):
            return
        selected = {tooth["index"] for tooth in self.teeth}
        for tooth in self._tooth_map:
            if tooth.index not in selected:
                self.teeth.append(self._tooth_entry(tooth))
        self.teeth.sort(key=lambda item: item["index"])
        self._after_selection_change()
        if self.teeth:
            self.show_step(2)

    def _select_none(self) -> None:
        if not self.teeth:
            return
        self.teeth.clear()
        self._after_selection_change()

    def _after_selection_change(self) -> None:
        self._rebuild_tooth_list()
        self._redraw_overlays()
        self._sync_number_grid()
        self.btn_carve.setEnabled(bool(self.teeth))
        self.btn_none.setEnabled(bool(self.teeth))
        self._update_nav()
        self.set_status(t("kole.selected_count", n=len(self.teeth)))

    def _rebuild_tooth_list(self) -> None:
        self.tooth_list.clear()
        for tooth in self.teeth:
            self.tooth_list.addItem(QListWidgetItem(
                t("kole.tooth_item", n=tooth["index"],
                  verts=int(tooth["mask"].sum()))))

    def _remove_selected_tooth(self) -> None:
        row = self.tooth_list.currentRow()
        if 0 <= row < len(self.teeth):
            self._toggle_tooth(self.teeth[row]["index"])

    def _redraw_overlays(self) -> None:
        """Rebuild every region/curve/badge actor from the current state."""
        if self.mesh is None:
            return
        self.viewer.remove_matching("region")
        self.viewer.remove_matching("curve")
        self.viewer.remove_matching("badge")
        # Overlays belong to the original surface; while the carved result is
        # on screen the mask vertices are no longer where they were drawn.
        if self.showing_result:
            return
        for i, tooth in enumerate(self.teeth):
            self.viewer.show_region(self.mesh.V, self.mesh.F, tooth["mask"],
                                    name=f"region{i}")
            self.viewer.show_curve(tooth["curve"], name=f"curve{i}")
        if self._tooth_map is not None and len(self._tooth_map):
            self.viewer.show_labels(
                np.vstack([tooth.center for tooth in self._tooth_map]),
                [tooth.index for tooth in self._tooth_map], name="badge")

    # ------------------------------------------------------------------ carve
    def _update_depth_label(self) -> None:
        depth = self.depth_slider.value() / 10.0
        self.depth_label.setText(t("kole.depth", value=f"{depth:.1f}"))

    def _current_options(self) -> dict:
        return {
            "depth_mm": self.depth_slider.value() / 10.0,
            "mode": "thin" if self.radio_thin.isChecked() else "normal",
            "extra_smooth": self.chk_extra.isChecked(),
            "aprox": self.chk_aprox.isChecked(),
        }

    def _start_carve(self) -> None:
        if self.mesh is None or not self.teeth:
            self.set_status(t("kole.no_tooth"))
            return
        options = self._current_options()
        mesh = self.mesh
        teeth = list(self.teeth)

        self.viewer.set_picking(False)
        self.set_busy(True)
        self.set_status(t("kole.carving"))

        run_task(lambda: self._carve_blocking(mesh, teeth, options),
                 on_done=self._carve_done,
                 on_error=self._carve_failed)

    def _carve_blocking(self, mesh: Mesh, teeth: list[dict], options: dict) -> Mesh:
        """Sequentially carve every selected tooth. Runs off the UI thread."""
        V = mesh.V.copy()
        F = mesh.F
        for index, tooth in enumerate(teeth):
            aprox = None
            if options["aprox"] and len(teeth) > 1:
                aprox = self._aprox_mask(V, teeth, index)
            with timed(log, f"carve tooth {index + 1}"):
                V, _ = carve_sulcus(
                    V, F, tooth["curve"],
                    tooth=tooth["mask"],
                    depth_mm=options["depth_mm"],
                    mode=options["mode"],
                    aprox=aprox,
                    aprox_reduction_mm=APROX_REDUCTION_MM,
                    extra_smooth=options["extra_smooth"],
                )
        return Mesh(V, F, mesh.colors)

    @staticmethod
    def _aprox_mask(V: np.ndarray, teeth: list[dict], index: int) -> np.ndarray:
        """Vertices near a *neighbouring* tooth's margin.

        Euclidean rather than geodesic distance: this is a soft "don't cut as
        deep between neighbours" hint, and running one Dijkstra per neighbour
        per carve would double the runtime for a 0.2 mm adjustment.
        """
        mask = np.zeros(len(V), bool)
        for other, tooth in enumerate(teeth):
            if other == index:
                continue
            dist, _ = cKDTree(tooth["curve"]).query(V)
            mask |= dist < APROX_RADIUS_MM
        return mask

    def _carve_done(self, result: Mesh) -> None:
        self.set_busy(False)
        self.result = result
        self._show_result()
        self.btn_toggle.setEnabled(True)
        self.btn_save.setEnabled(True)
        self.set_status(t("kole.done", verts=result.n_vertices))

    def _carve_failed(self, message: str) -> None:
        if self.step == 2:
            self.viewer.set_picking(True)
        self.fail(message)

    def _show_result(self) -> None:
        """Draw the carved surface and nothing else.

        A result actor drawn *over* the original one leaves two coincident
        surfaces in the scene: z-fighting, and a pick that hits the wrong one.
        Every other actor is therefore removed first.
        """
        if self.result is None:
            return
        self.showing_result = True
        self.viewer.remove_matching("region")
        self.viewer.remove_matching("curve")
        self.viewer.remove_matching("badge")
        self.viewer.remove("mesh")
        self.viewer.show_mesh(self.result, name="result", reset=False)
        self.btn_toggle.setText(t("btn.show_original"))

    def _show_original(self) -> None:
        if self.mesh is None:
            return
        self.showing_result = False
        self.viewer.remove("result")
        self.viewer.show_mesh(self.mesh, name="mesh", reset=False)
        self._redraw_overlays()
        self.btn_toggle.setText(t("btn.show_result"))

    def _toggle_result(self) -> None:
        if self.mesh is None or self.result is None:
            return
        if self.showing_result:
            self._show_original()
        else:
            self._show_result()

    # ------------------------------------------------------------------- save
    def _save(self) -> None:
        if self.result is None or self.source_path is None:
            return
        options = self._current_options()
        default = output_name(
            self.source_path.name, options["mode"], options["depth_mm"],
            aprox=options["aprox"], extra_smooth=options["extra_smooth"],
            lang=current_language())
        start = str(self.source_path.parent / default)

        filename, _ = QFileDialog.getSaveFileName(
            self, t("btn.save"), start, "STL (*.stl);;PLY (*.ply)")
        if not filename:
            return
        try:
            path = save_mesh(filename, self.result)
        except Exception as exc:
            log.exception("save failed")
            self.fail(f"{t('err.save')}: {exc}")
            return
        self.set_status(t("status.saved", name=path.name))
