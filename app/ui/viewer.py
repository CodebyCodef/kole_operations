"""The 3D viewport.

One VTK render window per page. The shipped app shares a single GL context for
the whole process, but that is an optimisation, not a behaviour: per-page
widgets are simpler to reason about and VTK handles four windows fine.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from pyvistaqt import QtInteractor

from ..core.model import Mesh, to_polydata
from ..utils.logger import get_logger

__all__ = ["Viewer"]

log = get_logger("viewer")

LIGHT_BG = "#eef1f6"
DARK_BG = "#1b1f27"
MESH_COLOR = "#d8e0ea"
CURVE_COLOR = "#ff8c1a"
PICK_COLOR = "#2f7fed"
LABEL_BG = "#16457f"


class Viewer(QWidget):
    """Thin wrapper over ``QtInteractor`` with the few calls the pages need."""

    surface_picked = Signal(object)      # np.ndarray point on the surface
    margin_clicked = Signal(object)      # surface point while margin mode is armed
    margin_drag_started = Signal(object)  # press on a handle, before any motion
    margin_dragged = Signal(object)       # surface point under the mouse
    margin_drag_ended = Signal()          # release; commit the edit once

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.plotter = QtInteractor(self)
        self.plotter.set_background(LIGHT_BG)
        self.plotter.add_axes()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plotter.interactor)

        self._picking = False
        self._margin_mode = False
        self._top_view = False
        self._actors: dict[str, object] = {}
        self._pending_pick: np.ndarray | None = None
        self._press_xy: tuple[int, int] | None = None
        self._margin_dragging = False
        self._margin_drag_claimed = False
        self._drag_picker = None

        # VTK reports a pick on mouse *press*, which is also the start of an
        # orbit. Release events only reach the interactor style (pyvista#4976),
        # so confirm the pick there, where the final pointer position is known.
        self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        # Handle dragging is a Qt-level gesture: swallowing the press before
        # VTK sees it is what keeps the camera still while a handle moves.
        self.plotter.interactor.installEventFilter(self)

    # ---------------------------------------------------------------- actors
    def show_mesh(self, mesh: Mesh, name: str = "mesh",
                  color: str | None = None, opacity: float = 1.0,
                  scalars: np.ndarray | None = None,
                  cmap: str | None = None,
                  reset: bool = True) -> None:
        pd = to_polydata(mesh.V, mesh.F, scalars)
        self.remove(name)
        if scalars is not None and cmap is not None:
            actor = self.plotter.add_mesh(
                pd, scalars="values", cmap=cmap, opacity=opacity,
                smooth_shading=True, name=name, show_scalar_bar=False)
        elif mesh.colors is not None and color is None:
            pd.point_data["colors"] = mesh.colors
            actor = self.plotter.add_mesh(
                pd, scalars="colors", rgb=True, opacity=opacity,
                smooth_shading=True, name=name, show_scalar_bar=False)
        else:
            actor = self.plotter.add_mesh(
                pd, color=color or MESH_COLOR, opacity=opacity,
                smooth_shading=True, name=name)
        self._actors[name] = actor
        if reset:
            self.reset_camera()

    def show_region(self, V: np.ndarray, F: np.ndarray, mask: np.ndarray,
                    name: str = "region") -> None:
        """Highlight a vertex mask by building the sub-mesh of its faces."""
        faces = F[mask[F].all(axis=1)]
        if len(faces) == 0:
            return
        self.remove(name)
        pd = to_polydata(V, faces)
        self._actors[name] = self.plotter.add_mesh(
            pd, color=PICK_COLOR, opacity=0.85, name=name, show_scalar_bar=False)

    def show_curve(self, points: np.ndarray, name: str = "curve",
                   color: str = CURVE_COLOR, width: int = 4) -> None:
        if points is None or len(points) < 2:
            return
        import pyvista as pv

        closed = np.vstack((points, points[0]))
        line = pv.lines_from_points(closed)
        self.remove(name)
        self._actors[name] = self.plotter.add_mesh(
            line, color=color, line_width=width, name=name, show_scalar_bar=False)

    def show_labels(self, points: np.ndarray, labels: Sequence[object],
                    name: str = "labels", color: str = LABEL_BG,
                    font_size: int = 14) -> None:
        """Draw numbered badges at ``points`` that stay visible through the mesh.

        One actor for the whole set: a per-tooth call would re-render the scene
        once per tooth and, on a 14-tooth arch, stall the first frame.
        """
        self.remove(name)
        pts = np.atleast_2d(np.asarray(points, np.float64))
        if pts.size == 0 or len(pts) == 0:
            return
        self._actors[name] = self.plotter.add_point_labels(
            pts, [str(label) for label in labels], name=name,
            font_size=font_size, text_color="#ffffff", shape_color=color,
            shape="rounded_rect", fill_shape=True, shape_opacity=0.95,
            margin=4, show_points=False, always_visible=True)

    def show_plane(self, origin: np.ndarray, normal: np.ndarray,
                   size: float, name: str = "plane") -> None:
        import pyvista as pv

        self.remove(name)
        plane = pv.Plane(center=origin, direction=normal,
                         i_size=size, j_size=size)
        self._actors[name] = self.plotter.add_mesh(
            plane, color="#e04b4b", opacity=0.35, name=name, show_scalar_bar=False)

    # -------------------------------------------------------------- selection
    def set_top_view(self, axis: np.ndarray, up: np.ndarray,
                     enabled: bool) -> None:
        """Lock or unlock a fixed orthographic view of the scan.

        The selection map is a bird's-eye projection: the user clicks teeth in a
        flat view, so the camera must not orbit while picking. ``axis`` is the
        viewing direction (from the model towards the camera) and ``up`` is the
        screen's up vector.
        """
        self._top_view = bool(enabled)
        try:
            camera = self.plotter.camera
            if not enabled:
                camera.SetParallelProjection(False)
                self.plotter.enable_trackball_style()
                self.plotter.render()
                return

            axis = np.asarray(axis, np.float64).reshape(3)
            up = np.asarray(up, np.float64).reshape(3)
            alen = float(np.linalg.norm(axis))
            ulen = float(np.linalg.norm(up))
            if alen <= 1e-12 or ulen <= 1e-12:
                raise ValueError("camera axis and up must be non-zero")
            axis = axis / alen
            up = up / ulen

            bounds = np.asarray(self.plotter.bounds, np.float64)
            if bounds.size == 6 and np.isfinite(bounds).all():
                lo, hi = bounds[0::2], bounds[1::2]
                centre = 0.5 * (lo + hi)
                spans = hi - lo
                extent = float(np.linalg.norm(spans))
                half_height = 0.5 * float(max(spans[0], spans[1], 1.0))
            else:
                centre = np.zeros(3)
                extent = 20.0
                half_height = 10.0
            distance = max(extent * 2.0, 1.0)

            camera.SetParallelProjection(True)
            camera.SetFocalPoint(*centre)
            camera.SetPosition(*(centre + axis * distance))
            camera.SetViewUp(*up)
            camera.SetParallelScale(max(0.6 * half_height, 0.5))
            camera.SetClippingRange(distance * 0.01, distance * 20.0)
            self.plotter.enable_image_style()
            self.plotter.render()
        except Exception:
            log.exception("top view could not be %s",
                          "enabled" if enabled else "disabled")

    def show_handles(self, points: np.ndarray, name: str = "handles",
                     active: int | None = None) -> None:
        """Draw draggable margin handles: all points, plus one active point."""
        import pyvista as pv

        pts = np.atleast_2d(np.asarray(points, np.float64))
        self.remove(name)
        self.remove(f"{name}_active")
        if pts.size == 0 or len(pts) == 0:
            return
        self._actors[name] = self.plotter.add_points(
            pv.PolyData(pts), color="#ffd23f", point_size=16,
            render_points_as_spheres=True, name=name)
        if active is not None and 0 <= int(active) < len(pts):
            self._actors[f"{name}_active"] = self.plotter.add_points(
                pv.PolyData(pts[[int(active)]]), color="#ff3b30",
                point_size=24, render_points_as_spheres=True,
                name=f"{name}_active")

    def set_margin_mode(self, enabled: bool) -> None:
        """Route surface clicks to ``margin_clicked`` while editing a margin."""
        self._margin_mode = bool(enabled)
        if not self._margin_mode:
            self._margin_dragging = False
            self._margin_drag_claimed = False
        self.set_picking(bool(enabled))
        if enabled:
            self.plotter.interactor.setCursor(Qt.CursorShape.CrossCursor)

    # --------------------------------------------------------- handle dragging
    def claim_margin_drag(self) -> None:
        """Called by the margin panel when a press landed on a handle.

        Only then may the viewer swallow the press; a press on empty space has
        to keep falling through to the camera/orbit style.
        """
        self._margin_drag_claimed = True

    def cancel_margin_drag(self) -> None:
        """Clear drag state without emitting the commit signal."""
        self._margin_dragging = False
        self._margin_drag_claimed = False

    def eventFilter(self, obj, event):  # noqa: N802 - Qt API name
        """Turn a press-on-handle and the following motion into a drag.

        Qt delivers these events before VTK's interactor style sees them. A
        claimed drag is swallowed completely, so the camera cannot orbit while
        the clinician is moving a margin point. Anything else is left alone.
        """
        if (obj is not self.plotter.interactor or not self._margin_mode):
            return super().eventFilter(obj, event)

        kind = event.type()
        if (kind == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton):
            point = self._surface_point_at(event)
            if point is None:
                return False
            self._margin_dragging = True
            self._margin_drag_claimed = False
            self.margin_drag_started.emit(point)
            if not self._margin_drag_claimed:
                # No handle was grabbed: let VTK start its normal orbit.
                self._margin_dragging = False
                return False
            return True

        if kind == QEvent.Type.MouseMove and self._margin_dragging:
            point = self._surface_point_at(event)
            if point is not None:
                self.margin_dragged.emit(point)
            return True

        if (kind == QEvent.Type.MouseButtonRelease
                and event.button() == Qt.MouseButton.LeftButton
                and self._margin_dragging):
            self._finish_margin_drag()
            return True

        return False

    def _finish_margin_drag(self) -> None:
        self.cancel_margin_drag()
        self.margin_drag_ended.emit()

    def _surface_point_at(self, event) -> np.ndarray | None:
        """Pick the scan surface under a Qt mouse event, ignoring overlays."""
        try:
            from vtkmodules.vtkRenderingCore import vtkCellPicker
        except Exception:  # pragma: no cover - VTK is always present in the UI
            return None
        try:
            widget = self.plotter.interactor
            pos = event.position()
            scale = widget.devicePixelRatioF()
            x = round(pos.x() * scale)
            y = round((widget.height() - pos.y() - 1.0) * scale)
            renderer = self.plotter.renderer
            actor = self._actors.get("mesh")
            if actor is None:
                actor = self._actors.get("result")
            if self._drag_picker is None:
                self._drag_picker = vtkCellPicker()
                self._drag_picker.SetTolerance(0.005)
            picker = self._drag_picker
            picker.InitializePickList()
            if actor is not None:
                picker.PickFromListOn()
                picker.AddPickList(actor)
            else:
                picker.PickFromListOff()
            if not picker.Pick(x, y, 0, renderer):
                return None
            if picker.GetCellId() < 0:
                return None
            return np.asarray(picker.GetPickPosition(), np.float64)
        except Exception:
            log.exception("surface pick failed during a margin drag")
            return None

    def remove(self, name: str) -> None:
        actor = self._actors.pop(name, None)
        if actor is not None:
            try:
                self.plotter.remove_actor(actor)
            except Exception:  # actor already gone with a cleared scene
                pass

    def remove_matching(self, prefix: str) -> None:
        """Remove every actor whose name starts with ``prefix``.

        Overlay names are indexed (``region0``, ``region1``...), and indices
        shift when a tooth is removed. Removing the whole prefix is the only
        way to guarantee no orphaned actor is left drawn on the next frame.
        """
        for name in [n for n in self._actors if n.startswith(prefix)]:
            self.remove(name)

    def clear(self) -> None:
        self.plotter.clear()
        # ``Plotter.clear`` also removes every light. An unlit actor is drawn
        # with ambient light only, which reads as a flat, transparent
        # silhouette. Restore the light kit for whatever is drawn next.
        self.plotter.enable_lightkit()
        self._actors.clear()

    def reset_camera(self) -> None:
        try:
            self.plotter.reset_camera()
        except Exception:
            log.debug("reset_camera ignored on an empty scene")

    # --------------------------------------------------------------- picking
    def set_picking(self, enabled: bool) -> None:
        """Arm or disarm surface picking, using the left mouse button.

        pyvista binds surface picking to a mouse *press* by default, and its
        default button is the right one. A left press is also how the user
        starts orbiting, so the pick is only emitted if the button is released
        without dragging; see :meth:`_on_release`.
        """
        if enabled == self._picking:
            return
        if not enabled:
            self._pending_pick = None
            self._press_xy = None
            self.plotter.interactor.unsetCursor()
        try:
            if enabled:
                self.plotter.enable_surface_point_picking(
                    callback=self._on_pick, show_message=False,
                    left_clicking=True, show_point=False)
                self.plotter.interactor.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.plotter.disable_picking()
            self._picking = enabled
        except Exception:
            log.exception("point picking could not be %s",
                          "enabled" if enabled else "disabled")

    def _on_pick(self, point) -> None:
        """Receive pyvista's pick; it is emitted once the click is complete."""
        if point is None:
            return
        self._pending_pick = np.asarray(point, dtype=np.float64)
        self._press_xy = self.plotter.interactor.GetEventPosition()

    def _on_release(self, *_args) -> None:
        """Emit the pending pick unless the pointer moved (i.e. an orbit)."""
        if not self._picking:
            return
        point, self._pending_pick = self._pending_pick, None
        press, self._press_xy = self._press_xy, None
        if point is None or press is None:
            return
        x, y = self.plotter.interactor.GetEventPosition()
        limit = QApplication.startDragDistance()
        if (x - press[0]) ** 2 + (y - press[1]) ** 2 > limit * limit:
            return
        if self._margin_mode:
            self.margin_clicked.emit(point)
        else:
            self.surface_picked.emit(point)

    # ----------------------------------------------------------------- theme
    def apply_theme(self, dark: bool) -> None:
        self.plotter.set_background(DARK_BG if dark else LIGHT_BG)
