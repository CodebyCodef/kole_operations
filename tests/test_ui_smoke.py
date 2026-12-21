"""Offscreen smoke test for the whole UI.

The Qt platform plugin is forced to ``offscreen`` by ``conftest.py``, so this
runs on a build agent with no display. It is deliberately shallow: it proves the
widgets construct, the tabs are wired and the viewer's actor bookkeeping is
self-consistent. Rendering quality is not testable this way.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

pytest.importorskip("PySide6")


@pytest.fixture(scope="session")
def qt_app():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(scope="session")
def window(qt_app):
    from app.ui.main_window import MainWindow
    from app.utils.settings import Settings

    win = MainWindow(Settings(language="tr", theme="light"))
    yield win
    win.deleteLater()


@pytest.fixture(scope="session")
def sphere():
    m = trimesh.creation.icosphere(subdivisions=2, radius=6.0)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int32)


def test_main_window_has_the_four_product_tabs(window):
    from app.utils.i18n import t

    assert window.tabs.count() == 4
    titles = [window.tabs.tabText(i) for i in range(4)]
    assert titles == [t("tab.kole"), t("tab.occlusion"), t("tab.repair"), t("tab.split")]


def test_every_tab_is_a_page_with_a_viewer(window):
    from app.ui.base import BasePage
    from PySide6.QtWidgets import QScrollArea

    for i in range(window.tabs.count()):
        page = window.tabs.widget(i)
        assert isinstance(page, BasePage)
        assert page.viewer is not None
        assert isinstance(page.panel_scroll, QScrollArea)
        assert page.panel_scroll.widget() is page.panel


def test_kole_page_starts_in_a_safe_state(window):
    page = window.kole
    assert page.mesh is None
    assert page.result is None
    assert page.teeth == []
    assert page._tooth_map is None
    assert not page.btn_carve.isEnabled()
    assert not page.btn_save.isEnabled()
    assert not page.btn_toggle.isEnabled()
    assert not page.btn_all.isEnabled()
    assert not page.btn_rescan.isEnabled()


def test_kole_controls_scroll_in_a_short_window(qt_app):
    from PySide6.QtTest import QTest

    from app.ui.page_kole import KolePage

    page = KolePage()
    page.resize(1100, 500)
    page.show()
    try:
        QTest.qWait(100)
        scrollbar = page.panel_scroll.verticalScrollBar()
        assert scrollbar.maximum() > 0
        scrollbar.setValue(scrollbar.maximum())
        assert scrollbar.value() == scrollbar.maximum()
    finally:
        page.viewer.clear()
        page.deleteLater()


def test_depth_slider_maps_to_millimetres(window):
    page = window.kole
    page.depth_slider.setValue(5)
    assert page._current_options()["depth_mm"] == pytest.approx(0.5)


def test_theme_toggle_flips_the_setting(window):
    from app.config import THEME_DARK, THEME_LIGHT

    start = window.settings.theme
    window._toggle_theme()
    expected = THEME_DARK if start == THEME_LIGHT else THEME_LIGHT
    assert window.settings.theme == expected
    window._toggle_theme()
    assert window.settings.theme == start


def test_viewer_actors_are_tracked_and_removed(window, sphere):
    from app.core.model import Mesh

    V, F = sphere
    viewer = window.split.viewer
    viewer.clear()

    viewer.show_mesh(Mesh(V, F), name="mesh")
    viewer.show_curve(V[:20], name="curve0")
    viewer.show_curve(V[20:40], name="curve1")
    assert {"mesh", "curve0", "curve1"} <= set(viewer._actors)

    viewer.remove_matching("curve")
    assert "mesh" in viewer._actors
    assert not [n for n in viewer._actors if n.startswith("curve")]

    viewer.clear()
    assert viewer._actors == {}


def test_viewer_renders_mesh_vertex_colors(qt_app, sphere):
    from app.core.model import Mesh
    from app.ui.viewer import Viewer

    V, F = sphere
    colors = np.tile(np.array([[200, 30, 60]], np.uint8), (len(V), 1))
    viewer = Viewer()
    try:
        viewer.show_mesh(Mesh(V, F, colors))
        rendered = viewer._actors["mesh"].mapper.dataset.point_data["colors"]
        assert np.array_equal(rendered, colors)
    finally:
        viewer.clear()


def test_showing_the_result_hides_the_original(window, sphere):
    """The original surface must leave the scene, not merely be covered."""
    from app.core.model import Mesh

    V, F = sphere
    page = window.kole
    page.mesh = Mesh(V, F)
    page.viewer.clear()
    page.viewer.show_mesh(page.mesh, name="mesh")

    page.result = Mesh(V + np.array([0.0, 0.0, 0.5]), F)
    page._show_result()

    assert page.showing_result
    assert "result" in page.viewer._actors
    assert "mesh" not in page.viewer._actors

    page._show_original()
    assert not page.showing_result
    assert "mesh" in page.viewer._actors
    assert "result" not in page.viewer._actors


def test_toggling_result_keeps_the_camera_where_the_user_left_it(
        window, sphere, monkeypatch):
    """A dentist zoomed into the margin must not be thrown back out."""
    from app.core.model import Mesh

    V, F = sphere
    page = window.kole
    page.mesh = Mesh(V, F)
    page.viewer.clear()
    page.viewer.show_mesh(page.mesh, name="mesh")

    camera = page.viewer.plotter.camera
    camera.SetPosition(1.0, 2.0, 3.0)
    camera.SetFocalPoint(4.0, 5.0, 6.0)
    camera.SetParallelScale(2.5)

    calls: list[str] = []
    monkeypatch.setattr(page.viewer, "reset_camera",
                        lambda: calls.append("reset"))

    page.result = Mesh(V + np.array([0.0, 0.0, 0.5]), F)
    page._show_result()
    page._show_original()

    assert calls == [], "the result/original toggle must not reset the camera"
    assert tuple(camera.GetPosition()) == (1.0, 2.0, 3.0)
    assert tuple(camera.GetFocalPoint()) == (4.0, 5.0, 6.0)
    assert camera.GetParallelScale() == pytest.approx(2.5)


def test_status_messages_reach_the_status_bar(window):
    window.kole.set_status("hello-status")
    assert window.statusBar().currentMessage() == "hello-status"


def test_contact_marking_paints_only_the_hit_vertices(window, sphere):
    from app.core.model import Mesh
    from app.ui.page_occlusion import CONTACT_RGB, mark_contacts

    V, F = sphere
    mesh = Mesh(V, F)
    hit = np.zeros(len(V), bool)
    hit[:5] = True

    marked = mark_contacts(mesh, hit)
    assert marked.colors is not None
    assert np.array_equal(marked.colors[:5], np.tile(CONTACT_RGB, (5, 1)))
    assert (marked.colors[5:] != CONTACT_RGB).any()
    assert marked.n_faces == mesh.n_faces
    # the input is not mutated
    assert mesh.colors is None


def test_contact_marking_tolerates_a_missing_mask(window, sphere):
    from app.core.model import Mesh
    from app.ui.page_occlusion import mark_contacts

    V, F = sphere
    marked = mark_contacts(Mesh(V, F), None)
    assert marked.colors is not None
    assert len(marked.colors) == len(V)


def test_clearing_the_viewer_keeps_the_scene_lit(qt_app):
    """``Plotter.clear()`` removes lights too; a mesh then renders as a flat
    silhouette that looks transparent. ``Viewer.clear`` must restore them."""
    from app.ui.viewer import Viewer

    viewer = Viewer()
    try:
        assert viewer.plotter.renderer.lights, "viewer starts unlit"
        viewer.clear()
        assert viewer.plotter.renderer.lights, "clear() left the scene unlit"
    finally:
        viewer.clear()


def test_surface_pick_emits_the_picked_point(qt_app, sphere):
    """The point pyvista passes to the callback is forwarded to the page."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    viewer = _shown_viewer(qt_app, sphere)
    try:
        picked: list = []
        viewer.surface_picked.connect(picked.append)
        viewer.set_picking(True)

        _click_viewer_centre(viewer, Qt.LeftButton)
        QTest.qWait(400)

        assert picked, "surface_picked was not emitted"
        assert abs(float(np.linalg.norm(picked[0])) - 6.0) < 0.5, \
            "the emitted point is not on the sphere"
    finally:
        viewer.set_picking(False)
        viewer.clear()


def _click_viewer_centre(viewer, button, *, drag_by=None):
    """Send real Qt mouse events to the VTK widget, as a user would."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    widget = viewer.plotter.interactor
    centre = QPoint(widget.width() // 2, widget.height() // 2)
    if drag_by is None:
        QTest.mouseClick(widget, button, Qt.NoModifier, centre)
        return
    QTest.mousePress(widget, button, Qt.NoModifier, centre)
    QTest.mouseMove(widget, centre + drag_by)
    QTest.qWait(400)  # let the debounce see the moved pointer
    QTest.mouseRelease(widget, button, Qt.NoModifier, centre + drag_by)


def _shown_viewer(qt_app, sphere):
    from PySide6.QtTest import QTest

    from app.core.model import Mesh
    from app.ui.viewer import Viewer

    V, F = sphere
    viewer = Viewer()
    viewer.resize(640, 480)
    viewer.show_mesh(Mesh(V, F))
    viewer.show()
    QTest.qWaitForWindowExposed(viewer)
    QTest.qWait(200)
    return viewer


def test_left_click_on_the_scan_emits_a_pick(qt_app, sphere):
    """The prompt says "click the scan"; a left click must actually select.

    pyvista binds surface picking to the right button by default, which is not
    what the UI promises.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    viewer = _shown_viewer(qt_app, sphere)
    try:
        picked: list = []
        viewer.surface_picked.connect(picked.append)
        viewer.set_picking(True)

        _click_viewer_centre(viewer, Qt.LeftButton)
        QTest.qWait(400)

        assert picked, "a left click did not select a point"
    finally:
        viewer.set_picking(False)
        viewer.clear()


def test_clicking_then_moving_the_mouse_still_selects(qt_app, sphere):
    """A click ends when the button is released, not when the mouse stops.

    Users move the pointer away immediately after clicking. Confirming the pick
    from a timer sampled after the press drops those clicks.
    """
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    viewer = _shown_viewer(qt_app, sphere)
    try:
        picked: list = []
        viewer.surface_picked.connect(picked.append)
        viewer.set_picking(True)

        widget = viewer.plotter.interactor
        centre = QPoint(widget.width() // 2, widget.height() // 2)
        QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, centre)
        QTest.mouseMove(widget, centre + QPoint(80, 0))
        QTest.qWait(400)

        assert picked, "a click was dropped because the pointer moved afterwards"
    finally:
        viewer.set_picking(False)
        viewer.clear()


def test_dragging_the_left_button_orbits_without_selecting(qt_app, sphere):
    """A left drag rotates the model; it must not be mistaken for a pick.

    Selecting is expensive (region growing), so a pick on every orbit would
    freeze the UI.
    """
    from PySide6.QtCore import QPoint, Qt

    viewer = _shown_viewer(qt_app, sphere)
    try:
        picked: list = []
        viewer.surface_picked.connect(picked.append)
        viewer.set_picking(True)

        _click_viewer_centre(viewer, Qt.LeftButton, drag_by=QPoint(60, 0))

        assert not picked, "orbiting the model selected a tooth"
    finally:
        viewer.set_picking(False)
        viewer.clear()


def test_teeth_are_detected_off_the_ui_thread(qt_app, sphere, monkeypatch):
    """Detection runs ~4 s on a real 366k-vertex scan; the window must stay alive.

    It belongs on the shared worker pool, with the page disabled until the map
    comes back.
    """
    import threading
    import time

    from PySide6.QtTest import QTest

    from app.core.model import Mesh
    from app.ui import page_kole

    V, F = sphere
    started = threading.Event()
    fake = _fake_tooth_map(V)

    def slow_detect(vertices, faces, **kwargs):
        started.set()
        time.sleep(0.5)
        return fake

    monkeypatch.setattr(page_kole, "detect_teeth", slow_detect)

    page = page_kole.KolePage()
    page.mesh = Mesh(V, F)
    page.viewer.show_mesh(page.mesh)
    try:
        began = time.perf_counter()
        page._detect()
        elapsed = time.perf_counter() - began

        assert elapsed < 0.2, f"_detect blocked the UI for {elapsed:.2f}s"
        assert started.wait(1.0), "detection never reached a worker"
        assert not page.isEnabled(), "the page should be disabled while detecting"

        deadline = time.perf_counter() + 5
        while page._tooth_map is None and time.perf_counter() < deadline:
            QTest.qWait(50)

        assert page._tooth_map is not None, "detection never finished"
        assert len(page._tooth_map) == 3
        assert page.isEnabled(), "the page stayed disabled after detection"
        assert "badge" in page.viewer._actors, "the tooth numbers were not drawn"
        assert page.btn_all.isEnabled()
    finally:
        page.viewer.clear()
        page.deleteLater()


def test_clicking_a_tooth_selects_the_whole_tooth(qt_app, sphere):
    """One click, one crown -- independent of where inside it the user clicked."""
    from app.core.model import Mesh
    from app.ui.page_kole import KolePage

    V, F = sphere
    page = KolePage()
    page.mesh = Mesh(V, F)
    page.viewer.show_mesh(page.mesh)
    page._tooth_map = _fake_tooth_map(V)
    try:
        crown = page._tooth_map.by_index(2)
        middle = V[np.flatnonzero(crown.mask)][0]
        page._on_pick(middle)
        assert [t["index"] for t in page.teeth] == [2]
        assert page.btn_carve.isEnabled()
        assert page.tooth_list.count() == 1

        # clicking again toggles the tooth off
        page._on_pick(middle)
        assert page.teeth == []
        assert not page.btn_carve.isEnabled()
    finally:
        page.viewer.clear()
        page.deleteLater()


def test_every_click_inside_a_crown_gives_the_same_tooth(qt_app, sphere):
    """The old radius selection moved when the click moved inside the crown."""
    from app.core.model import Mesh
    from app.ui.page_kole import KolePage

    V, F = sphere
    page = KolePage()
    page.mesh = Mesh(V, F)
    page._tooth_map = _fake_tooth_map(V)
    try:
        for index in (1, 2, 3):
            crown = page._tooth_map.by_index(index)
            points = V[np.flatnonzero(crown.mask)]
            for point in (points[np.argmin(points[:, 0])],
                          points[np.argmax(points[:, 0])],
                          crown.center):
                page._select_none()
                page._on_pick(point)
                assert [tooth["index"] for tooth in page.teeth] == [index], (
                    f"click at {point.round(2)} resolved to the wrong crown")
    finally:
        page.viewer.clear()
        page.deleteLater()


def test_clicking_the_background_selects_nothing(qt_app, sphere):
    from app.core.model import Mesh
    from app.ui.page_kole import KolePage
    from app.utils.i18n import t

    V, F = sphere
    page = KolePage()
    page.mesh = Mesh(V, F)
    page._tooth_map = _fake_tooth_map(V)
    try:
        page._on_pick(np.array([0.0, 0.0, 100.0]))
        assert page.teeth == []
        assert page.status_label.text() == t("kole.pick_miss")
    finally:
        page.viewer.clear()
        page.deleteLater()


def test_select_all_and_none(qt_app, sphere):
    from app.core.model import Mesh
    from app.ui.page_kole import KolePage

    V, F = sphere
    page = KolePage()
    page.mesh = Mesh(V, F)
    page._tooth_map = _fake_tooth_map(V)
    try:
        page._select_all()
        assert [t["index"] for t in page.teeth] == [1, 2, 3]
        assert page.tooth_list.count() == 3
        assert page.btn_none.isEnabled()

        page._select_none()
        assert page.teeth == []
        assert page.tooth_list.count() == 0
        assert not page.btn_carve.isEnabled()
    finally:
        page.viewer.clear()
        page.deleteLater()


def _fake_tooth_map(V):
    """Three vertical bands of the sphere, standing in for detected crowns."""
    from app.core.tooth_map import Tooth, ToothMap

    teeth = []
    for i, (lo, hi) in enumerate(((-6.0, -2.0), (-2.0, 2.0), (2.0, 6.0)), start=1):
        mask = (V[:, 0] >= lo) & (V[:, 0] < hi)
        assert mask.any()
        points = V[mask]
        teeth.append(Tooth(index=i, mask=mask, curve=points[:8],
                           center=points.mean(axis=0)))
    return ToothMap(teeth, V)


def test_worker_callbacks_run_on_the_ui_thread(qt_app):
    """A plain lambda must not be invoked on the worker thread.

    ``run_task`` promises that callbacks run on the UI thread. Auto-connections
    break that promise for lambdas, which then touch widgets from the pool.
    """
    import threading
    import time

    from PySide6.QtTest import QTest

    from app.workers import run_task

    main = threading.main_thread()
    seen: list = []
    done: list = []

    def work():
        time.sleep(0.05)
        return 42

    run_task(work, on_done=lambda value: (
        seen.append(threading.current_thread()), done.append(value)))

    deadline = time.perf_counter() + 5
    while not done and time.perf_counter() < deadline:
        QTest.qWait(20)

    assert done == [42]
    assert seen == [main], "on_done ran off the UI thread"


def test_viewer_supports_every_primitive_the_pages_use(qt_app, sphere):
    """Guards against a pyvista/VTK upgrade breaking a call the pages depend on."""
    from app.core.model import Mesh
    from app.ui.viewer import Viewer

    V, F = sphere
    viewer = Viewer()
    try:
        viewer.show_mesh(Mesh(V, F), name="mesh")
        viewer.show_region(V, F, V[:, 2] > 3.0, name="region0")
        viewer.show_curve(V[:40], name="curve0")
        viewer.show_plane(np.zeros(3), np.array([0.0, 0.0, 1.0]),
                          size=20.0, name="plane")
        viewer.show_mesh(Mesh(V, F), name="tinted", reset=False,
                         scalars=np.where(V[:, 2] > 3.0, 1.0, 0.0),
                         cmap="coolwarm")
        viewer.set_picking(True)
        viewer.set_picking(False)
        viewer.apply_theme(True)
        viewer.apply_theme(False)
        assert {"mesh", "region0", "curve0", "plane", "tinted"} == set(viewer._actors)
    finally:
        viewer.clear()


# ------------------------------------------------------- selection and handles
def test_top_view_locks_an_orthographic_camera(window, sphere):
    from app.core.model import Mesh

    V, F = sphere
    viewer = window.kole.viewer
    viewer.clear()
    viewer.show_mesh(Mesh(V, F))
    viewer.set_top_view(np.array([0.0, 0.0, 1.0]),
                        np.array([1.0, 0.0, 0.0]), True)
    assert viewer.plotter.camera.GetParallelProjection()
    assert viewer._top_view
    viewer.set_top_view(np.array([0.0, 0.0, 1.0]),
                        np.array([1.0, 0.0, 0.0]), False)
    assert not viewer._top_view
    viewer.clear()


def test_handles_are_one_actor_and_active_is_separate(window, sphere):
    V, _ = sphere
    viewer = window.kole.viewer
    viewer.clear()
    viewer.show_handles(V[:8], active=2)
    assert "handles" in viewer._actors
    assert "handles_active" in viewer._actors
    viewer.clear()


# ------------------------------------------------------------- wizard and map
def test_kole_has_five_steps_and_devam_moves_forward(qt_app, sphere):
    from app.core.model import Mesh
    from app.ui.page_kole import KolePage

    V, F = sphere
    page = KolePage()
    page.mesh = Mesh(V, F)
    page._tooth_map = _fake_tooth_map(V)
    try:
        page._select_all()
        assert page.step == 2
        page._next_step()
        assert page.step == 3
        page._next_step()
        assert page.step == 4
    finally:
        page.viewer.clear()
        page.deleteLater()


def test_back_is_available_after_carving_and_returns_to_the_original(
        qt_app, sphere):
    """After a carve the dentist must be able to go back to depth/selection."""
    from app.core.model import Mesh
    from app.ui.page_kole import KolePage

    V, F = sphere
    page = KolePage()
    page.mesh = Mesh(V, F)
    page.viewer.show_mesh(page.mesh)
    page._tooth_map = _fake_tooth_map(V)
    try:
        page._select_all()
        page.show_step(5)
        assert page.step == 5
        assert not page.btn_back.isHidden(), \
            "the review step lost the way back"

        page.result = Mesh(V + np.array([0.0, 0.0, 0.5]), F)
        page._show_result()
        assert page.showing_result

        camera = page.viewer.plotter.camera
        camera.SetPosition(1.0, 2.0, 3.0)
        camera.SetFocalPoint(4.0, 5.0, 6.0)

        page._previous_step()
        assert page.step == 4
        assert not page.showing_result
        assert "mesh" in page.viewer._actors
        assert "result" not in page.viewer._actors
        assert not page.btn_back.isHidden()
        assert not page.btn_next.isHidden()
        assert tuple(camera.GetPosition()) == (1.0, 2.0, 3.0)
        assert tuple(camera.GetFocalPoint()) == (4.0, 5.0, 6.0)
    finally:
        page.viewer.clear()
        page.deleteLater()


def test_selection_map_is_top_down_and_grid_toggles(qt_app, sphere):
    from app.core.model import Mesh
    from app.ui.page_kole import KolePage

    V, F = sphere
    page = KolePage()
    page.mesh = Mesh(V, F)
    page.viewer.show_mesh(page.mesh)
    page._tooth_map = _fake_tooth_map(V)
    try:
        page._enter_selection()
        assert page.viewer._top_view
        page.number_grid[1].click()
        assert [tooth["index"] for tooth in page.teeth] == [1]
        page.number_grid[1].click()
        assert page.teeth == []
    finally:
        page.viewer.clear()
        page.deleteLater()


# ------------------------------------------------------------- margin editor
def test_margin_panel_moves_a_control_and_updates_mask(qt_app, sphere):
    from app.core.model import Mesh
    from app.ui.margin_editor import MarginPanel
    from app.ui.viewer import Viewer

    V, F = sphere
    source = _fake_tooth_map(V).by_index(1)
    teeth = [{"index": 1, "mask": source.mask, "curve": source.curve,
              "controls": None, "auto_curve": source.curve.copy(),
              "auto_mask": source.mask.copy()}]
    viewer = Viewer()
    panel = MarginPanel(teeth, Mesh(V, F), viewer)
    try:
        panel.set_active(1)
        before = teeth[0]["curve"].copy()
        target = V[np.argmin(np.linalg.norm(V - np.array([6.0, 0.0, 0.0]),
                                            axis=1))]
        panel.handle_surface_click(target)
        assert not np.array_equal(teeth[0]["curve"], before)
        assert teeth[0]["mask"].shape == source.mask.shape
    finally:
        viewer.set_margin_mode(False)
        viewer.clear()


def test_margin_panel_drag_moves_the_handle_live_and_commits_on_release(
        qt_app, sphere):
    """Pressing on a handle and dragging must move it, not orbit the camera."""
    from app.core.model import Mesh
    from app.ui.margin_editor import MarginPanel
    from app.ui.viewer import Viewer

    V, F = sphere
    source = _fake_tooth_map(V).by_index(1)
    teeth = [{"index": 1, "mask": source.mask.copy(),
              "curve": source.curve.copy(), "controls": None,
              "auto_curve": source.curve.copy(),
              "auto_mask": source.mask.copy()}]
    viewer = Viewer()
    panel = MarginPanel(teeth, Mesh(V, F), viewer)
    try:
        panel.set_active(1)
        edit = panel._edits[1]
        start = edit.controls[0].copy()
        target = V[np.argmin(np.linalg.norm(V - np.array([0.0, 6.0, 0.0]),
                                            axis=1))]
        before_mask = teeth[0]["mask"].copy()

        panel.begin_handle_drag(start)
        assert viewer._margin_drag_claimed, "the viewer must swallow the drag"
        assert panel._dragging

        panel.drag_handle_to(target)
        moved = panel._edits[1].controls[0]
        assert np.linalg.norm(moved - start) > 1.0, "the handle did not follow"
        assert np.array_equal(teeth[0]["mask"], before_mask), \
            "the expensive mask rebuild must wait for release"

        panel.end_handle_drag()
        assert not viewer._margin_drag_claimed
        assert not panel._dragging
        assert not np.array_equal(teeth[0]["mask"], before_mask)
    finally:
        viewer.set_margin_mode(False)
        viewer.clear()


def test_viewer_swallows_a_handle_drag_but_lets_empty_space_orbit(
        qt_app, sphere, monkeypatch):
    """Only a press that grabs a handle may block the camera interaction."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    from app.core.model import Mesh
    from app.ui.margin_editor import MarginPanel
    from app.ui.viewer import Viewer

    V, F = sphere
    source = _fake_tooth_map(V).by_index(1)
    teeth = [{"index": 1, "mask": source.mask.copy(),
              "curve": source.curve.copy(), "controls": None,
              "auto_curve": source.curve.copy(),
              "auto_mask": source.mask.copy()}]
    viewer = Viewer()
    panel = MarginPanel(teeth, Mesh(V, F), viewer)
    try:
        panel.set_active(1)
        start = panel._edits[1].controls[0].copy()
        target = V[np.argmin(np.linalg.norm(V - np.array([0.0, 6.0, 0.0]),
                                            axis=1))]
        widget = viewer.plotter.interactor
        monkeypatch.setattr(viewer, "_surface_point_at", lambda _event: start)

        def mouse(kind, button=Qt.LeftButton, buttons=Qt.LeftButton):
            return QMouseEvent(kind, QPointF(10.0, 10.0),
                               QPointF(10.0, 10.0), button, buttons,
                               Qt.KeyboardModifier.NoModifier)

        press = mouse(QEvent.Type.MouseButtonPress)
        assert viewer.eventFilter(widget, press) is True, \
            "a handle press must not reach the camera style"

        monkeypatch.setattr(viewer, "_surface_point_at", lambda _event: target)
        move = mouse(QEvent.Type.MouseMove, Qt.NoButton, Qt.LeftButton)
        assert viewer.eventFilter(widget, move) is True
        assert np.linalg.norm(panel._edits[1].controls[0] - start) > 1.0

        release = mouse(QEvent.Type.MouseButtonRelease, Qt.LeftButton,
                        Qt.NoButton)
        assert viewer.eventFilter(widget, release) is True
        assert not viewer._margin_drag_claimed

        # A press away from every handle is not a drag: the camera keeps its
        # normal orbit behaviour.
        monkeypatch.setattr(viewer, "_surface_point_at",
                            lambda _event: V[np.argmin(np.linalg.norm(
                                V - np.array([0.0, -6.0, 0.0]), axis=1))])
        assert viewer.eventFilter(widget, mouse(QEvent.Type.MouseButtonPress)) is False
    finally:
        viewer.set_margin_mode(False)
        viewer.clear()


def test_margin_cancel_restores_curve_and_mask(qt_app, sphere):
    from app.core.model import Mesh
    from app.ui.margin_editor import MarginPanel
    from app.ui.viewer import Viewer

    V, F = sphere
    source = _fake_tooth_map(V).by_index(1)
    teeth = [{"index": 1, "mask": source.mask.copy(),
              "curve": source.curve.copy(), "controls": None,
              "auto_curve": source.curve.copy(),
              "auto_mask": source.mask.copy()}]
    viewer = Viewer()
    panel = MarginPanel(teeth, Mesh(V, F), viewer)
    try:
        panel.set_active(1)
        panel.handle_surface_click(V[0])
        panel.cancelled.emit()
        assert np.array_equal(teeth[0]["curve"], teeth[0]["auto_curve"])
        assert np.array_equal(teeth[0]["mask"], teeth[0]["auto_mask"])
    finally:
        viewer.set_margin_mode(False)
        viewer.clear()


def test_new_tooth_creates_a_mask_and_curve(qt_app, sphere):
    from app.core.model import Mesh
    from app.ui.margin_editor import MarginPanel
    from app.ui.viewer import Viewer

    V, F = sphere
    source = _fake_tooth_map(V).by_index(1)
    teeth = [{"index": 1, "mask": source.mask.copy(),
              "curve": source.curve.copy(), "controls": None,
              "auto_curve": source.curve.copy(),
              "auto_mask": source.mask.copy()}]
    viewer = Viewer()
    panel = MarginPanel(teeth, Mesh(V, F), viewer)
    try:
        panel.start_new_tooth()
        for point in (V[0], V[1], V[2]):
            panel.add_new_tooth_point(point)
        created = panel.finish_new_tooth()
        assert created is not None
        assert created["mask"].any()
        assert len(created["curve"]) >= 3
    finally:
        viewer.set_margin_mode(False)
        viewer.clear()


# ---------------------------------------------------- margin wiring into page
def test_edited_margin_reaches_the_carve(qt_app, sphere, monkeypatch):
    import time

    from PySide6.QtTest import QTest

    from app.core.model import Mesh
    from app.ui import page_kole

    V, F = sphere
    seen = {}

    def fake_carve(V, F, curve, **kwargs):
        seen["curve"] = np.asarray(curve).copy()
        seen["tooth"] = np.asarray(kwargs["tooth"]).copy()
        return V, np.zeros(len(V))

    monkeypatch.setattr(page_kole, "carve_sulcus", fake_carve)
    page = page_kole.KolePage()
    page.mesh = Mesh(V, F)
    try:
        page._tooth_map = _fake_tooth_map(V)
        page._toggle_tooth(1)
        page.show_step(3)
        page.margin_panel.set_active(1)
        target = V[np.argmin(np.linalg.norm(V - np.array([6.0, 0.0, 0.0]),
                                            axis=1))]
        page.margin_panel.handle_surface_click(target)
        page.margin_panel.accepted.emit()
        page._next_step()
        page._start_carve()

        deadline = time.perf_counter() + 5.0
        while "curve" not in seen and time.perf_counter() < deadline:
            QTest.qWait(20)

        assert np.array_equal(seen["curve"], page.teeth[0]["curve"])
        assert np.array_equal(seen["tooth"], page.teeth[0]["mask"])
    finally:
        page.viewer.clear()
        page.deleteLater()
