"""Margin correction panel.

The detector draws one closed line per tooth. This panel lets the clinician
correct that line before it is cut, and keeps the protected vertex mask in sync
with what is drawn: after every edit the mask is rebuilt by a geodesic flood
from the tooth centre, blocked by the edited curve.

The panel is deliberately Qt-thin. All geometry lives in
:mod:`app.core.margin_edit`; this file only turns clicks and buttons into calls
on that model, and republishes the result to the page through signals.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QVBoxLayout, QWidget)
from scipy.spatial import cKDTree

from ..core.margin import fit_margin_curve
from ..core.margin_edit import (MarginEdit, add_control, from_tooth,
                                mask_from_curve, move_control, remove_control,
                                reset, shift, smooth, undo)
from ..utils.i18n import t

__all__ = ["MarginPanel"]

CONTROL_COUNT = 8
GRAB_MM = 2.0
DRAG_GRAB_MM = 3.0
SHIFT_STEP_MM = 0.1


class MarginPanel(QWidget):
    """Edit every selected tooth's margin, one tooth at a time."""

    changed = Signal()
    accepted = Signal()
    cancelled = Signal()

    def __init__(self, teeth: list[dict], mesh, viewer,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.teeth = teeth
        self.mesh = mesh
        self.viewer = viewer
        self._tree = cKDTree(np.asarray(mesh.V, np.float64))
        self._edits: dict[int, MarginEdit] = {}
        self._active: int | None = None
        self._active_control: int | None = None
        self._mode = "move"
        self._new_points: list[np.ndarray] = []
        self._new_tooth_mode = False
        self._shift_mm = 0.0
        self._dragging = False
        self._drag_origin: MarginEdit | None = None
        self._drag_moved = False

        self.viewer.margin_drag_started.connect(self.begin_handle_drag)
        self.viewer.margin_dragged.connect(self.drag_handle_to)
        self.viewer.margin_drag_ended.connect(self.end_handle_drag)

        self._build_ui()
        self.cancelled.connect(self._restore_all)

    # ------------------------------------------------------------------- UI
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        hint = QLabel(t("margin.hint"))
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        layout.addWidget(hint)

        nav = QHBoxLayout()
        self.btn_prev = QPushButton("◀")
        self.btn_prev.clicked.connect(lambda: self._step_tooth(-1))
        self.active_label = QLabel()
        self.active_label.setAlignment(self.active_label.alignment())
        self.btn_next_tooth = QPushButton("▶")
        self.btn_next_tooth.clicked.connect(lambda: self._step_tooth(1))
        nav.addWidget(self.btn_prev)
        nav.addWidget(self.active_label, 1)
        nav.addWidget(self.btn_next_tooth)
        layout.addLayout(nav)

        row = QHBoxLayout()
        self.btn_add = QPushButton(t("margin.add_point"))
        self.btn_add.setCheckable(True)
        self.btn_add.clicked.connect(lambda: self._set_mode("add"))
        self.btn_delete = QPushButton(t("margin.remove_point"))
        self.btn_delete.setCheckable(True)
        self.btn_delete.clicked.connect(lambda: self._set_mode("delete"))
        row.addWidget(self.btn_add)
        row.addWidget(self.btn_delete)
        layout.addLayout(row)

        shift_row = QGridLayout()
        self.btn_in = QPushButton(t("margin.shift_in"))
        self.btn_in.clicked.connect(lambda: self._shift(-SHIFT_STEP_MM))
        self.btn_out = QPushButton(t("margin.shift_out"))
        self.btn_out.clicked.connect(lambda: self._shift(SHIFT_STEP_MM))
        self.shift_label = QLabel()
        shift_row.addWidget(self.btn_in, 0, 0)
        shift_row.addWidget(self.shift_label, 0, 1)
        shift_row.addWidget(self.btn_out, 0, 2)
        layout.addLayout(shift_row)

        self.btn_smooth = QPushButton(t("margin.smooth"))
        self.btn_smooth.clicked.connect(self._smooth)
        layout.addWidget(self.btn_smooth)

        row2 = QHBoxLayout()
        self.btn_undo = QPushButton(t("margin.undo"))
        self.btn_undo.clicked.connect(self._undo)
        self.btn_reset = QPushButton(t("margin.reset"))
        self.btn_reset.clicked.connect(self._reset)
        row2.addWidget(self.btn_undo)
        row2.addWidget(self.btn_reset)
        layout.addLayout(row2)

        self.btn_new_tooth = QPushButton(t("margin.new_tooth"))
        self.btn_new_tooth.clicked.connect(self.start_new_tooth)
        layout.addWidget(self.btn_new_tooth)
        self.btn_finish_tooth = QPushButton(t("margin.finish"))
        self.btn_finish_tooth.clicked.connect(self._finish_clicked)
        self.btn_finish_tooth.hide()
        layout.addWidget(self.btn_finish_tooth)

        layout.addStretch(1)

        self.btn_ok = QPushButton(t("margin.ok"))
        self.btn_ok.setObjectName("primary")
        self.btn_ok.clicked.connect(self.accept)
        layout.addWidget(self.btn_ok)
        self.btn_cancel = QPushButton(t("margin.cancel"))
        self.btn_cancel.clicked.connect(self.cancelled.emit)
        layout.addWidget(self.btn_cancel)

        self._update_labels()

    def _update_labels(self) -> None:
        if self._active is None:
            self.active_label.setText("")
        else:
            position = self._position(self._active)
            self.active_label.setText(t(
                "margin.active", n=self._active, total=len(self.teeth),
                position=position + 1))
        self.shift_label.setText(t("margin.shift_readout",
                                   value=f"{self._shift_mm:+.1f}"))

    # -------------------------------------------------------------- tooth set
    def _entry(self, index: int) -> dict | None:
        for entry in self.teeth:
            if entry["index"] == index:
                return entry
        return None

    def _position(self, index: int) -> int:
        for position, entry in enumerate(self.teeth):
            if entry["index"] == index:
                return position
        return 0

    def _seed(self, entry: dict) -> np.ndarray:
        centre = entry.get("center")
        if centre is not None:
            return np.asarray(centre, np.float64)
        mask = entry.get("mask")
        if mask is not None and np.any(mask):
            return np.asarray(self.mesh.V, np.float64)[mask].mean(axis=0)
        return np.asarray(entry["curve"], np.float64).mean(axis=0)

    def _edit_for(self, entry: dict) -> MarginEdit:
        index = int(entry["index"])
        cached = self._edits.get(index)
        if cached is not None and np.array_equal(cached.curve, entry["curve"]):
            return cached

        curve = np.asarray(entry["curve"], np.float64)
        auto_curve = np.asarray(
            entry.get("auto_curve", curve), np.float64)
        if entry.get("controls") is not None:
            controls = np.asarray(entry["controls"], np.float64)
            edit = MarginEdit(index=index, controls=controls.copy(),
                              curve=curve.copy(),
                              auto_controls=controls.copy(),
                              auto_curve=auto_curve.copy(), history=[])
        else:
            shim = SimpleNamespace(index=index, curve=curve)
            edit = from_tooth(shim, self.mesh.V, count=CONTROL_COUNT,
                              tree=self._tree)
            # The detected curve is authoritative until the user moves a
            # handle; refitting it would silently change the protected zone.
            edit.curve = curve.copy()
            edit.auto_curve = auto_curve.copy()
        self._edits[index] = edit
        return edit

    def set_active(self, index: int) -> None:
        entry = self._entry(int(index))
        if entry is None:
            return
        self._active = int(index)
        self._active_control = 0
        self._shift_mm = 0.0
        self._mode = "move"
        self._dragging = False
        self._drag_origin = None
        self._drag_moved = False
        self._edits[self._active] = self._edit_for(entry)
        self.viewer.set_margin_mode(True)
        self._draw(entry)
        self._update_labels()

    def _step_tooth(self, delta: int) -> None:
        if not self.teeth or self._active is None:
            return
        position = self._position(self._active) + int(delta)
        position = max(0, min(position, len(self.teeth) - 1))
        self.set_active(self.teeth[position]["index"])

    # ---------------------------------------------------------------- drawing
    def _draw(self, entry: dict | None = None, region: bool = True) -> None:
        self.viewer.remove_matching("handles")
        self.viewer.remove_matching("margin_curve")
        if region:
            self.viewer.remove_matching("margin_region")
        if self._active is None:
            return
        entry = entry or self._entry(self._active)
        if entry is None:
            return
        edit = self._edits.get(self._active)
        if edit is not None:
            self.viewer.show_handles(edit.controls, name="handles",
                                     active=self._active_control)
            self.viewer.show_curve(edit.curve, name="margin_curve", width=5)
        if region and self.mesh is not None:
            mask = entry.get("mask")
            if mask is not None and np.any(mask):
                self.viewer.show_region(self.mesh.V, self.mesh.F, mask,
                                        name="margin_region")

    # ------------------------------------------------------------------ edits
    def _set_mode(self, mode: str) -> None:
        self._mode = mode if self._mode != mode else "move"
        self.btn_add.setChecked(self._mode == "add")
        self.btn_delete.setChecked(self._mode == "delete")

    def _nearest_control(self, points: np.ndarray, point: np.ndarray,
                         radius: float | None = GRAB_MM) -> int | None:
        if len(points) == 0:
            return None
        distances = np.linalg.norm(np.asarray(points) - point, axis=1)
        index = int(np.argmin(distances))
        if radius is not None and float(distances[index]) > float(radius):
            return None
        return index

    def begin_handle_drag(self, point: np.ndarray) -> None:
        """Press on a handle: grab it, but only if the press was close enough.

        The viewer has already swallowed nothing at this point; calling
        :meth:`Viewer.claim_margin_drag` is what tells it this press is a drag
        rather than the start of a camera orbit.
        """
        if self._new_tooth_mode or self._mode != "move" or self._active is None:
            return
        entry = self._entry(self._active)
        edit = self._edits.get(self._active)
        if entry is None or edit is None:
            return
        nearest = self._nearest_control(edit.controls, point,
                                        radius=DRAG_GRAB_MM)
        if nearest is None:
            return
        self._active_control = nearest
        self._dragging = True
        self._drag_origin = edit
        self._drag_moved = False
        self._shift_mm = 0.0
        self.viewer.claim_margin_drag()
        self._draw(entry)
        self._update_labels()

    def drag_handle_to(self, point: np.ndarray) -> None:
        """Live preview while the mouse is down.

        The protected mask is deliberately *not* rebuilt here: a geodesic
        flood on a real 366k-vertex scan is too slow for mouse motion. The
        line and handles follow the cursor, and the mask is rebuilt once on
        release, which is the only state the carve ever reads.
        """
        if not self._dragging or self._active is None or self._drag_origin is None:
            return
        entry = self._entry(self._active)
        if entry is None or self._active_control is None:
            return
        preview = move_control(self._drag_origin, self._active_control, point,
                               self.mesh.V, tree=self._tree)
        entry["controls"] = preview.controls.copy()
        entry["curve"] = preview.curve.copy()
        self._edits[self._active] = preview
        self._drag_moved = True
        self._draw(entry, region=False)

    def end_handle_drag(self) -> None:
        """Release: rebuild the mask once and publish the finished edit."""
        if not self._dragging:
            return
        self._dragging = False
        self.viewer.cancel_margin_drag()
        origin, self._drag_origin = self._drag_origin, None
        moved = self._drag_moved
        self._drag_moved = False
        if self._active is None:
            return
        entry = self._entry(self._active)
        edit = self._edits.get(self._active)
        if entry is None:
            return
        if moved and edit is not None:
            self._commit(entry, edit)
        elif origin is not None:
            self._edits[self._active] = origin
            entry["controls"] = origin.controls.copy()
            entry["curve"] = origin.curve.copy()
            self._draw(entry)

    def handle_surface_click(self, point: np.ndarray) -> None:
        """Apply one surface click according to the current mode."""
        point = np.asarray(point, np.float64).reshape(3)
        if self._new_tooth_mode:
            self.add_new_tooth_point(point)
            return
        if self._active is None:
            return
        entry = self._entry(self._active)
        edit = self._edits.get(self._active)
        if entry is None or edit is None:
            return

        if self._mode == "add":
            self._commit(entry, add_control(edit, point, self.mesh.V,
                                            tree=self._tree))
            self._set_mode("move")
            return

        if self._mode == "delete":
            index = self._nearest_control(edit.controls, point)
            if index is not None:
                try:
                    edit = remove_control(edit, index, self.mesh.V,
                                          tree=self._tree)
                except ValueError:
                    pass
                else:
                    self._active_control = min(index, len(edit.controls) - 1)
                    self._commit(entry, edit)
            self._set_mode("move")
            return

        nearest = self._nearest_control(edit.controls, point)
        if nearest is not None:
            self._active_control = nearest
            self._draw(entry)
            return
        if self._active_control is None:
            self._active_control = self._nearest_control(
                edit.controls, point, radius=None)
            self._draw(entry)
            return
        self._commit(entry, move_control(edit, self._active_control, point,
                                         self.mesh.V, tree=self._tree))

    def _commit(self, entry: dict, edit: MarginEdit,
                mask: np.ndarray | None = None) -> None:
        index = int(entry["index"])
        entry["controls"] = edit.controls.copy()
        entry["curve"] = edit.curve.copy()
        if mask is None:
            seed = self._seed(entry)
            mask = mask_from_curve(self.mesh.V, self.mesh.F, edit.curve,
                                   seed, tree=self._tree)
            if not np.any(mask):
                # A leak through an open curve: keep the last good zone rather
                # than freezing half the scan.
                mask = entry.get("mask")
        if mask is not None:
            entry["mask"] = np.asarray(mask, bool)
        self._edits[index] = edit
        self._draw(entry)
        self._update_labels()
        self.changed.emit()

    def _shift(self, mm: float) -> None:
        if self._active is None:
            return
        entry = self._entry(self._active)
        edit = self._edits.get(self._active)
        if entry is None or edit is None:
            return
        seed = self._seed(entry)
        occlusal = seed - edit.controls.mean(axis=0)
        edit = shift(edit, mm, self.mesh.V, tree=self._tree,
                     occlusal=occlusal)
        self._shift_mm += float(mm)
        self._commit(entry, edit)

    def _smooth(self) -> None:
        if self._active is None:
            return
        entry = self._entry(self._active)
        edit = self._edits.get(self._active)
        if entry is not None and edit is not None:
            self._commit(entry, smooth(edit, self.mesh.V, iterations=1,
                                       tree=self._tree))

    def _undo(self) -> None:
        if self._active is None:
            return
        entry = self._entry(self._active)
        edit = self._edits.get(self._active)
        if entry is not None and edit is not None:
            self._commit(entry, undo(edit))

    def _reset(self) -> None:
        if self._active is None:
            return
        entry = self._entry(self._active)
        edit = self._edits.get(self._active)
        if entry is None or edit is None:
            return
        self._shift_mm = 0.0
        self._active_control = 0
        self._commit(entry, reset(edit), mask=entry.get("auto_mask"))

    # ------------------------------------------------------------- accept/cancel
    def accept(self) -> None:
        """Accept this tooth; move to the next, or finish the margin step."""
        if self._active is None:
            self.accepted.emit()
            return
        position = self._position(self._active)
        if position + 1 < len(self.teeth):
            self.set_active(self.teeth[position + 1]["index"])
        else:
            self.viewer.set_margin_mode(False)
            self.accepted.emit()

    def _restore_all(self) -> None:
        for entry in self.teeth:
            entry["curve"] = np.array(entry["auto_curve"], copy=True)
            entry["mask"] = np.array(entry["auto_mask"], copy=True)
            entry["controls"] = None
        self._edits.clear()
        self._active_control = None
        self._mode = "move"
        self._dragging = False
        self._drag_origin = None
        self._drag_moved = False
        self.viewer.set_margin_mode(False)
        self.viewer.remove_matching("handles")
        self.viewer.remove_matching("margin_curve")
        self.viewer.remove_matching("margin_region")
        self.changed.emit()

    # --------------------------------------------------------------- new tooth
    def start_new_tooth(self) -> None:
        """Enter draw mode: the next clicks collect a brand-new boundary."""
        self._new_points = []
        self._new_tooth_mode = True
        self.viewer.set_margin_mode(True)
        self.btn_finish_tooth.show()
        self.btn_new_tooth.setEnabled(False)

    def add_new_tooth_point(self, point: np.ndarray) -> None:
        if not self._new_tooth_mode:
            return
        point = np.asarray(point, np.float64).reshape(3)
        _, index = self._tree.query(point)
        self._new_points.append(np.asarray(self.mesh.V, np.float64)[int(index)])
        self.viewer.show_handles(np.vstack(self._new_points),
                                 name="new_tooth")

    def finish_new_tooth(self) -> dict | None:
        if len(self._new_points) < 3:
            return None
        points = np.vstack(self._new_points)
        try:
            curve = fit_margin_curve(points, self.mesh.V, tree=self._tree)
        except ValueError:
            return None
        seed = points.mean(axis=0)
        mask = mask_from_curve(self.mesh.V, self.mesh.F, curve, seed,
                               tree=self._tree)
        used = {int(entry["index"]) for entry in self.teeth}
        index = 1
        while index in used:
            index += 1
        entry = {
            "index": index,
            "mask": mask,
            "curve": curve,
            "controls": None,
            "auto_curve": curve.copy(),
            "auto_mask": mask.copy(),
            "center": seed.copy(),
        }
        self.teeth.append(entry)
        self.teeth.sort(key=lambda item: item["index"])

        self._new_tooth_mode = False
        self._new_points = []
        self.btn_finish_tooth.hide()
        self.btn_new_tooth.setEnabled(True)
        self.viewer.remove_matching("new_tooth")
        self.set_active(index)
        self.changed.emit()
        return entry

    def _finish_clicked(self) -> None:
        self.finish_new_tooth()
