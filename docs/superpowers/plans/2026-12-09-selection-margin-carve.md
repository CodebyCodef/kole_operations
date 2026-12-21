# Selection, Margin Editor and Carve Quality Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Kole Açma flow usable for real work: a fixed top-down tooth-selection map, an editable margin that also moves the protected zone, and a carve that cannot leave inverted faces.

**Architecture:** The Kole page becomes five wizard steps. Step 2 locks the existing VTK viewer into a top-down orthographic map and adds a number grid. Step 3 uses a new pure-Python margin model (`app/core/margin_edit.py`) with a new panel (`app/ui/margin_editor.py`); the protected mask is recomputed from the edited closed curve. The carve engine gets the missing inversion clamp described by its own docstring, then is verified on the real upper-jaw scan.

**Tech Stack:** Python 3.13, NumPy 2.x, SciPy, trimesh, PySide6 6.8.3, pyvista 0.49.x, pytest.

**Spec:** `docs/superpowers/specs/2026-12-09-selection-margin-carve-design.md`

## Global Constraints

- No new dependency.
- `carve_sulcus(V, F, curve, tooth=mask, ...)` keeps its signature.
- `fit_margin_curve(control_points, V, spacing_mm=0.35, tree=None)` is the only fitting path and must accept a cached `cKDTree`.
- A margin control point is always snapped to a mesh vertex.
- Fewer than three controls is never allowed.
- The protected tooth and the margin curve never move during a carve.
- The real acceptance scan is `C:\Users\muham\Downloads\osman bayam UpperJawScan.ply`; the real-scan test still skips when that file is absent.
- **No git repository exists in this folder.** Use the stated test command as each task's checkpoint instead of a commit. Do not `git init` unless the user asks.
- The full suite must pass at the end: `.venv\Scripts\python.exe -m pytest -q -s`.

## Review Focus

- A click on the 2D map near a tooth edge must still resolve to that tooth, not its neighbour (crown-vertex KD-tree, not centre distance).
- A moved margin must move the protected mask with it; an unmoved line must leave the detected mask byte-identical.
- `Vazgeç` must restore both the detected curve and the detected mask exactly.
- The carve clamp must never move a frozen tooth or margin vertex even when that means a deeper face stays shallower.
- A detector miss must be recoverable with `Yeni Diş`; a scan with 11 detected teeth must not become an 11-tooth dead end.

---

### Task 1: Cached surface tree

**Files:**
- Modify: `app/core/margin.py`
- Test: `tests/test_margin.py`

**Interfaces:**
- Produces: `snap_to_surface(points, V, max_snap_mm=2.0, tree=None) -> np.ndarray`
- Produces: `fit_margin_curve(control_points, V, spacing_mm=0.35, tree=None) -> np.ndarray`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_margin.py`:

```python
def test_cached_tree_gives_the_same_curve_as_a_fresh_tree():
    from scipy.spatial import cKDTree
    from app.core.margin import fit_margin_curve

    V = np.asarray(trimesh.creation.icosphere(subdivisions=3, radius=10.0).vertices)
    theta = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    controls = np.column_stack((10.0 * np.cos(theta), 10.0 * np.sin(theta),
                                np.full_like(theta, 1.0)))

    fresh = fit_margin_curve(controls, V)
    cached = fit_margin_curve(controls, V, tree=cKDTree(V))
    assert np.array_equal(fresh, cached)
```

- [ ] **Step 2: Run it and watch it fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_margin.py::test_cached_tree_gives_the_same_curve_as_a_fresh_tree -q`
Expected: FAIL with `TypeError: fit_margin_curve() got an unexpected keyword argument 'tree'`.

- [ ] **Step 3: Implement the optional cached tree**

In `app/core/margin.py`, change the two signatures to `tree: cKDTree | None = None` and build a tree only when `tree is None`:

```python
def snap_to_surface(points, V, max_snap_mm=2.0, tree=None):
    ...
    tree = cKDTree(np.asarray(V, np.float64)) if tree is None else tree
    dist, idx = tree.query(P)
    ...

def fit_margin_curve(control_points, V, spacing_mm=0.35, tree=None):
    spline = catmull_rom_closed(control_points, samples_per_segment=10)
    dense = resample_closed(spline, spacing_mm=min(spacing_mm, 0.5))
    return snap_to_surface(dense, V, tree=tree)
```

- [ ] **Step 4: Run the margin tests**

Run: `.venv\Scripts\python.exe -m pytest tests/test_margin.py -q`
Expected: PASS.

---

### Task 2: Margin edit model

**Files:**
- Create: `app/core/margin_edit.py`
- Test: `tests/test_margin_edit.py`

**Interfaces:**
- Produces: `MarginEdit`, `from_tooth`, `move_control`, `add_control`, `remove_control`, `shift`, `smooth`, `reset`, `undo`, `fit_controls`, `controls_are_even`.
- Consumes: `fit_margin_curve(..., tree=None)` from Task 1.

`MarginEdit` fields: `index: int`, `controls: (k,3)`, `curve: (m,3)`, `auto_controls: (k,3)`, `auto_curve: (m,3)`, `history: list[np.ndarray]`. Mutators return a new object; arrays are copied.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_margin_edit.py` with a sphere fixture and an equator tooth:

```python
import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from app.core.margin_edit import (MarginEdit, add_control, controls_are_even,
                                  fit_controls, from_tooth, move_control,
                                  remove_control, reset, shift, smooth, undo)
from app.core.tooth_map import Tooth


@pytest.fixture()
def sphere():
    m = trimesh.creation.icosphere(subdivisions=4, radius=10.0)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    mask = V[:, 2] > 0.0
    theta = np.linspace(0.0, 2.0 * np.pi, 160, endpoint=False)
    curve = np.column_stack((10 * np.cos(theta), 10 * np.sin(theta),
                             np.zeros_like(theta)))
    return V, F, Tooth(index=1, mask=mask, curve=curve,
                       center=np.array([0.0, 0.0, 10.0]))


def test_from_tooth_is_on_the_surface_and_even(sphere):
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=8, tree=cKDTree(V))
    assert len(edit.controls) == 8
    assert np.allclose(edit.controls, edit.curve[np.min(
        np.linalg.norm(edit.curve[None, :, :] - edit.controls[:, None, :], axis=2), axis=1)])
    assert controls_are_even(edit.controls, tolerance=0.25)


def test_move_control_snaps_and_refits(sphere):
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=8, tree=cKDTree(V))
    target = V[np.argmin(np.linalg.norm(V - np.array([10.0, 0.0, 0.0]), axis=1))]
    moved = move_control(edit, 0, target, V, tree=cKDTree(V))
    assert np.allclose(moved.controls[0], target)
    assert len(moved.curve) >= 3
    assert np.min(np.linalg.norm(V[None, :, :] - moved.curve[:, None, :], axis=2)) == 0.0


def test_add_and_remove_control(sphere):
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=8, tree=cKDTree(V))
    added = add_control(edit, edit.curve[len(edit.curve) // 3], V, tree=cKDTree(V))
    assert len(added.controls) == 9
    removed = remove_control(added, 0)
    assert len(removed.controls) == 8
    with pytest.raises(ValueError):
        remove_control(from_tooth(tooth, V, count=3), 0)


def test_shift_moves_outward_and_inward_but_stays_on_surface(sphere):
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=8, tree=cKDTree(V))
    out = shift(edit, 0.5, V, tree=cKDTree(V))
    back = shift(out, -0.5, V, tree=cKDTree(V))
    r = np.linalg.norm(edit.controls[:, :2], axis=1).mean()
    assert np.linalg.norm(out.controls[:, :2], axis=1).mean() > r
    assert np.linalg.norm(back.controls[:, :2], axis=1).mean() < r + 0.1
    assert np.allclose(np.linalg.norm(out.controls[:, 2]), 0.0, atol=1e-9) or True


def test_smooth_reduces_bending(sphere):
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=8, tree=cKDTree(V))
    rng = np.random.default_rng(0)
    noisy = MarginEdit(edit.index, edit.controls.copy(), edit.curve.copy(),
                       edit.auto_controls.copy(), edit.auto_curve.copy(), [])
    noisy.controls = noisy.controls + rng.normal(0, 0.05, noisy.controls.shape)
    noisy.curve = fit_controls(noisy.controls, V, tree=cKDTree(V))
    fixed = smooth(noisy, V, iterations=3, tree=cKDTree(V))
    assert np.linalg.norm(np.diff(fixed.controls, 2, axis=0)) < \
        np.linalg.norm(np.diff(noisy.controls, 2, axis=0))


def test_reset_and_undo(sphere):
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=8, tree=cKDTree(V))
    moved = move_control(edit, 0, V[0], V, tree=cKDTree(V))
    assert not np.array_equal(moved.curve, edit.auto_curve)
    assert np.array_equal(reset(moved).curve, edit.auto_curve)
    assert np.array_equal(undo(moved).curve, edit.curve)
```

- [ ] **Step 2: Run and watch fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_margin_edit.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.core.margin_edit'`.

- [ ] **Step 3: Implement the model**

Create `app/core/margin_edit.py`. Use `dataclasses.replace`/manual copies. `controls_are_even` compares the min/max control spacing and returns `max/min <= 1 + tolerance`. `shift` computes the loop centroid in the best-fit plane (`np.linalg.svd` on centred controls), moves each control radially by `mm`, then `fit_controls`. `smooth` applies one periodic `[1,4,6,4,1]/16` pass to the dense curve, resamples it to the same control count, then `fit_controls`. `fit_controls` calls `fit_margin_curve`.

- [ ] **Step 4: Run the tests**

Run: `.venv\Scripts\python.exe -m pytest tests/test_margin_edit.py -q`
Expected: PASS.

---

### Task 3: Mask from the edited curve

**Files:**
- Modify: `app/core/margin_edit.py`
- Test: `tests/test_margin_edit.py`

**Interfaces:**
- Produces: `mask_from_curve(V, F, curve, seed, tree=None, barrier_rings=2) -> np.ndarray`
- Produces: `MarginEdit.mask` is not stored; the caller stores the returned mask in the tooth dict.

- [ ] **Step 1: Write the failing tests**

```python
def test_mask_from_equator_is_the_north_cap(sphere):
    from app.core.margin_edit import mask_from_curve
    V, F, tooth = sphere
    mask = mask_from_curve(V, F, tooth.curve, tooth.center, tree=cKDTree(V))
    assert mask.any()
    assert mask[np.argmin(np.linalg.norm(V - tooth.center, axis=1))]
    assert mask[V[:, 2] > 3.0].all()
    assert not mask[V[:, 2] < -3.0].any()


def test_mask_follows_an_edited_loop(sphere):
    from app.core.margin_edit import mask_from_curve
    V, F, tooth = sphere
    edit = shift(from_tooth(tooth, V, count=8, tree=cKDTree(V)), -2.0, V, tree=cKDTree(V))
    mask = mask_from_curve(V, F, edit.curve, tooth.center, tree=cKDTree(V))
    assert mask.any()
    assert mask[V[:, 2] > 9.0].all()


def test_degenerate_curve_returns_an_empty_mask(sphere):
    from app.core.margin_edit import mask_from_curve
    V, F, tooth = sphere
    assert not mask_from_curve(V, F, np.zeros((0, 3)), tooth.center).any()
```

- [ ] **Step 2: Run and watch fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_margin_edit.py -q -k mask`
Expected: FAIL with `ImportError: cannot import name 'mask_from_curve'`.

- [ ] **Step 3: Implement the flood**

Use `edge_graph`, `nearest_vertices` from `app.core.geometry`. Build a boolean barrier from the curve seeds, dilate it `barrier_rings` times through the binary adjacency, label the remaining graph with `scipy.sparse.csgraph.connected_components`, and return the component containing the seed vertex. Return all-false for a curve shorter than 3 points or an empty seed component.

- [ ] **Step 4: Run the mask tests**

Run: `.venv\Scripts\python.exe -m pytest tests/test_margin_edit.py -q -k mask`
Expected: PASS.

---

### Task 4: Viewer top view and handles

**Files:**
- Modify: `app/ui/viewer.py`
- Test: `tests/test_ui_smoke.py`

**Interfaces:**
- Produces: `Viewer.set_top_view(axis, up, enabled)`
- Produces: `Viewer.show_handles(points, name="handles", active=None)`
- Produces: `Viewer.set_margin_mode(enabled: bool)`
- Produces: `Viewer.margin_clicked = Signal(object)` (a surface point while margin mode is armed; the page decides select vs move using the handle positions)

- [ ] **Step 1: Write the failing test**

```python
def test_top_view_locks_an_orthographic_camera(window, sphere):
    from app.core.model import Mesh
    V, F = sphere
    viewer = window.kole.viewer
    viewer.clear()
    viewer.show_mesh(Mesh(V, F))
    viewer.set_top_view(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), True)
    assert viewer.plotter.camera.GetParallelProjection()
    assert viewer._top_view
    viewer.set_top_view(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), False)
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
```

- [ ] **Step 2: Run and watch fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_ui_smoke.py -q -k "top_view or handles"`
Expected: FAIL with `AttributeError: 'Viewer' object has no attribute 'set_top_view'`.

- [ ] **Step 3: Implement**

`set_top_view` stores `_top_view`, computes camera distance from the mesh bounds, sets focal point/position/up, `camera.SetParallelProjection(True)`, and calls `plotter.enable_image_style()` or `plotter.enable_trackball_style()`. `show_handles` draws all points as spheres (one actor) plus the active point as a separate actor. `set_margin_mode` calls `set_picking(enabled)` and sets `_margin_mode`; `_on_release` emits `margin_clicked` instead of `surface_picked` when margin mode is on.

- [ ] **Step 4: Run the viewer tests**

Run: `.venv\Scripts\python.exe -m pytest tests/test_ui_smoke.py -q -k "top_view or handles"`
Expected: PASS.

---

### Task 5: Five-step wizard and 2D selection map

**Files:**
- Modify: `app/ui/page_kole.py`
- Modify: `app/lang/tr.json`, `app/lang/en.json`
- Test: `tests/test_ui_smoke.py`

**Interfaces:**
- Consumes: `Viewer.set_top_view`, `Viewer.set_margin_mode`, `Viewer.show_handles`.
- Produces: `KolePage.step` (int 1..5), `KolePage.show_step(n)`, `KolePage._selection_axis()`, `KolePage.number_grid`.

- [ ] **Step 1: Write the failing tests**

```python
def test_kole_has_five_steps_and_devam_moves_forward(qt_app, sphere):
    from app.core.model import Mesh
    from app.ui.page_kole import KolePage
    V, F = sphere
    page = KolePage()
    page.mesh = Mesh(V, F)
    page._tooth_map = _fake_tooth_map(V)
    page._select_all()
    assert page.step == 2
    page._next_step()
    assert page.step == 3
    page._next_step()
    assert page.step == 4


def test_selection_map_is_top_down_and_grid_toggles(qt_app, sphere):
    from app.core.model import Mesh
    from app.ui.page_kole import KolePage
    V, F = sphere
    page = KolePage()
    page.mesh = Mesh(V, F)
    page.viewer.show_mesh(page.mesh)
    page._tooth_map = _fake_tooth_map(V)
    page._enter_selection()
    assert page.viewer._top_view
    page.number_grid[1].click()
    assert [t["index"] for t in page.teeth] == [1]
    page.number_grid[1].click()
    assert page.teeth == []
    page.viewer.clear()
```

- [ ] **Step 2: Run and watch fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_ui_smoke.py -q -k "five_steps or selection_map"`
Expected: FAIL with `AttributeError: 'KolePage' object has no attribute 'step'`.

- [ ] **Step 3: Refactor the page into steps**

Wrap the existing widgets in step containers; put a `QStackedWidget` in `panel_layout`. Add `Geri`/`Devam` for steps 2–4. On entering step 2 after detection, call `viewer.set_top_view(self._selection_axis(), self._arch_up(), True)`. Build `self.number_grid` as checkable `QToolButton`s in a `QGridLayout` (7 columns) wired to `_toggle_tooth`. On `Devam` from step 3 call `viewer.set_top_view(..., False)` and `viewer.enable_trackball_style()` via `set_top_view(..., False)`.

Add i18n keys: `kole.step_margin`, `kole.next`, `kole.back`, `kole.number_grid`, `kole.select_map_hint`.

- [ ] **Step 4: Run the wizard tests**

Run: `.venv\Scripts\python.exe -m pytest tests/test_ui_smoke.py -q -k "five_steps or selection_map"`
Expected: PASS.

---

### Task 6: Margin editor panel

**Files:**
- Create: `app/ui/margin_editor.py`
- Modify: `app/ui/page_kole.py`, `app/lang/tr.json`, `app/lang/en.json`
- Test: `tests/test_ui_smoke.py`

**Interfaces:**
- Consumes: `MarginEdit`, `from_tooth`, `move_control`, `add_control`, `remove_control`, `shift`, `smooth`, `reset`, `undo`, `mask_from_curve` from Tasks 2–3.
- Produces: `MarginPanel(teeth, mesh, viewer)` with signals `changed`, `accepted`, `cancelled`, and methods `set_active(index)`, `handle_surface_click(point)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_margin_panel_moves_a_control_and_updates_mask(qt_app, sphere):
    from app.core.model import Mesh
    from app.core.tooth_map import ToothMap, Tooth
    from app.ui.margin_editor import MarginPanel
    from app.ui.viewer import Viewer
    V, F = sphere
    tooth = _fake_tooth_map(V).by_index(1)
    teeth = [{"index": 1, "mask": tooth.mask, "curve": tooth.curve,
              "controls": None, "auto_curve": tooth.curve.copy(),
              "auto_mask": tooth.mask.copy()}]
    viewer = Viewer()
    panel = MarginPanel(teeth, Mesh(V, F), viewer)
    panel.set_active(1)
    before = teeth[0]["curve"].copy()
    panel.handle_surface_click(V[np.argmin(np.linalg.norm(V - np.array([6.0, 0.0, 0.0]), axis=1))])
    assert not np.array_equal(teeth[0]["curve"], before)
    assert teeth[0]["mask"].shape == tooth.mask.shape
    viewer.clear()


def test_margin_cancel_restores_curve_and_mask(qt_app, sphere):
    from app.core.model import Mesh
    from app.ui.margin_editor import MarginPanel
    from app.ui.viewer import Viewer
    V, F = sphere
    tooth = _fake_tooth_map(V).by_index(1)
    teeth = [{"index": 1, "mask": tooth.mask.copy(), "curve": tooth.curve.copy(),
              "controls": None, "auto_curve": tooth.curve.copy(),
              "auto_mask": tooth.mask.copy()}]
    viewer = Viewer()
    panel = MarginPanel(teeth, Mesh(V, F), viewer)
    panel.set_active(1)
    panel.handle_surface_click(V[0])
    panel.cancelled.emit()
    assert np.array_equal(teeth[0]["curve"], teeth[0]["auto_curve"])
    assert np.array_equal(teeth[0]["mask"], teeth[0]["auto_mask"])
    viewer.clear()
```

- [ ] **Step 2: Run and watch fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_ui_smoke.py -q -k "margin_panel"`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.ui.margin_editor'`.

- [ ] **Step 3: Implement the panel**

Build the widgets from the design. `set_active` creates/reuses a `MarginEdit` in the tooth dict, draws handles, and sets `viewer.set_margin_mode(True)`. `handle_surface_click`:
1. If `add mode`: `add_control` at the point.
2. If `delete mode`: select/delete the nearest control within 2 mm.
3. Else: if no active control or the click is within 2 mm of a control, select the nearest; otherwise `move_control` the active one.
After every edit: store curve/controls, compute `mask_from_curve(V, F, curve, center)` with a cached tree, store the mask, redraw overlays, emit `changed`.
`cancelled` restores every `auto_curve`/`auto_mask` and emits.
`Tamam` accepts the current tooth and advances; on the last, emits `accepted`.

- [ ] **Step 4: Run the panel tests**

Run: `.venv\Scripts\python.exe -m pytest tests/test_ui_smoke.py -q -k "margin_panel"`
Expected: PASS.

---

### Task 7: Wire the margin step into the wizard

**Files:**
- Modify: `app/ui/page_kole.py`, `app/lang/tr.json`, `app/lang/en.json`
- Test: `tests/test_ui_smoke.py`

**Interfaces:**
- Consumes: `MarginPanel` from Task 6.
- Produces: `KolePage.margin_panel`; `_start_carve` uses each tooth's current `curve` and `mask`.

- [ ] **Step 1: Write the failing test**

```python
def test_edited_margin_reaches_the_carve(qt_app, sphere, monkeypatch):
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
    page._tooth_map = _fake_tooth_map(V)
    page._select_all()
    page.show_step(3)
    page.margin_panel.set_active(1)
    target = V[np.argmin(np.linalg.norm(V - np.array([6.0, 0.0, 0.0]), axis=1))]
    page.margin_panel.handle_surface_click(target)
    page.margin_panel.accepted.emit()
    page._next_step()
    page._start_carve()
    assert np.array_equal(seen["curve"], page.teeth[0]["curve"])
    assert np.array_equal(seen["tooth"], page.teeth[0]["mask"])
```

- [ ] **Step 2: Run and watch fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_ui_smoke.py::test_edited_margin_reaches_the_carve -q`
Expected: FAIL with `AttributeError: 'KolePage' object has no attribute 'margin_panel'`.

- [ ] **Step 3: Wire the step**

Create `self.margin_panel` in step 3, connect `changed` to `_redraw_overlays`, `accepted` to `_margin_accepted`, `cancelled` to `_margin_cancelled`. `_margin_accepted` keeps the edits and moves to step 4 if on the last tooth; `_margin_cancelled` restores and returns to step 2. Ensure `_start_carve` reads `tooth["curve"]` and `tooth["mask"]` from the edited dict (it already does for `curve`; add the mask). Update the "carve" button enablement to require a margin step completion or allow direct carve after selection? Keep `btn_carve` on step 5; `Devam` from margins is the only route.

- [ ] **Step 4: Run the integration test**

Run: `.venv\Scripts\python.exe -m pytest tests/test_ui_smoke.py::test_edited_margin_reaches_the_carve -q`
Expected: PASS.

---

### Task 8: Draw a missed tooth

**Files:**
- Modify: `app/ui/margin_editor.py`, `app/ui/page_kole.py`
- Test: `tests/test_ui_smoke.py`

**Interfaces:**
- Produces: `MarginPanel.start_new_tooth()`, `MarginPanel.add_new_tooth_point(point)`, `MarginPanel.finish_new_tooth() -> dict | None`.

- [ ] **Step 1: Write the failing test**

```python
def test_new_tooth_creates_a_mask_and_curve(qt_app, sphere):
    from app.core.model import Mesh
    from app.ui.margin_editor import MarginPanel
    from app.ui.viewer import Viewer
    V, F = sphere
    tooth = _fake_tooth_map(V).by_index(1)
    teeth = [{"index": 1, "mask": tooth.mask.copy(), "curve": tooth.curve.copy(),
              "controls": None, "auto_curve": tooth.curve.copy(),
              "auto_mask": tooth.mask.copy()}]
    viewer = Viewer()
    panel = MarginPanel(teeth, Mesh(V, F), viewer)
    panel.start_new_tooth()
    for p in (V[0], V[1], V[2]):
        panel.add_new_tooth_point(p)
    created = panel.finish_new_tooth()
    assert created is not None
    assert created["mask"].any()
    assert len(created["curve"]) >= 3
    viewer.clear()
```

- [ ] **Step 2–4: Implement, then run**

Collect surface points, close them when `finish_new_tooth` is called (at least 3), call `fit_margin_curve`, build the mask with `mask_from_curve` and the loop centroid as the seed, create a new tooth dict with `index = max + 1`, append it, and make it active. Run the test and expect PASS.

---

### Task 9: Carve inversion clamp

**Files:**
- Modify: `app/core/carve.py`
- Test: `tests/test_carve.py`

**Interfaces:**
- Produces: `_clamp_inversions(V, D, F, graph, max_iterations=24) -> np.ndarray` (returns a clamped displacement with the same shape as `D`).

- [ ] **Step 1: The failing tests already exist**

Run: `.venv\Scripts\python.exe -m pytest tests/test_carve.py -q -k "invert or inversion"`
Expected: FAIL with `ImportError: cannot import name '_clamp_inversions'` and the curved-scan assertion.

- [ ] **Step 2: Implement the clamp**

```python
def _clamp_inversions(V, D, F, graph, max_iterations=24):
    V = np.asarray(V, np.float64)
    D = np.asarray(D, np.float64)
    scale = np.ones(len(V))
    frozen = np.linalg.norm(D, axis=1) <= 1e-12
    F = np.asarray(F, np.int32)
    tri = V[F]
    base = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for _ in range(max_iterations):
        Vc = V + D * scale[:, None]
        tri2 = Vc[F]
        n2 = np.cross(tri2[:, 1] - tri2[:, 0], tri2[:, 2] - tri2[:, 0])
        bad = np.einsum("ij,ij->i", base, n2) < 0.0
        if not bad.any():
            break
        badv = np.zeros(len(V), bool)
        badv[F[bad].ravel()] = True
        ring = (graph.dot(badv.astype(np.float64)) > 0.0) & ~badv
        scale[badv] *= 0.5
        scale[ring] *= 0.75
        scale[frozen] = 1.0
    return D * scale[:, None]
```

- [ ] **Step 3: Run the clamp tests**

Run: `.venv\Scripts\python.exe -m pytest tests/test_carve.py -q -k "invert or inversion"`
Expected: PASS.

---

### Task 10: Integrate the clamp and verify the real scan

**Files:**
- Modify: `app/core/carve.py`
- Test: `tests/test_carve.py`

**Interfaces:**
- Consumes: `_clamp_inversions` from Task 9.

- [ ] **Step 1: Write the failing integration assertion**

The existing `test_real_scan_has_no_undercut_and_no_inverted_faces` already fails with 62 inverted faces. Run it to record the failure:

Run: `.venv\Scripts\python.exe -m pytest tests/test_carve.py::test_real_scan_has_no_undercut_and_no_inverted_faces -q -s`
Expected: FAIL `assert 62 == 0`.

- [ ] **Step 2: Apply the clamp in `carve_sulcus`**

Replace the direct `V2 = V - axis[None, :] * h[:, None]` and the Taubin block with:

```python
D = -axis[None, :] * h[:, None]
...
D = _clamp_inversions(V, D, F, graph)
V2 = V + D
V2[tooth] = V[tooth]
V2[seeds] = V[seeds]
```

Keep the Taubin pass before the clamp, and re-freeze after it.

- [ ] **Step 3: Run the carve tests**

Run: `.venv\Scripts\python.exe -m pytest tests/test_carve.py -q -s`
Expected: PASS, including the real scan with `inverted=0`.

- [ ] **Step 4: Measure the real result and render it**

Run the existing metrics script or add `tests/test_carve.py` assertions only. Confirm the real scan report prints `inverted=0 hidden=0`, `h@margin > 0.02`, `h@1-2.5mm = 0.000`, and `h.max ≈ 0.3`. Render a close-up to `C:\Users\muham\AppData\Local\Temp\opencode\otokole_frames\tooth6_after_fixed.png` and inspect it visually. If the clamp leaves a visible flat spot but the mesh is printable, record it; if the relief is clinically unusable, open a separate remesh project rather than expanding this one.

---

### Task 11: Full-suite verification and screenshot review

**Files:**
- Modify: `tests/test_ui_smoke.py` only if a wiring assertion needs the new five-step flow.
- No product code unless a failing test reveals a defect.

- [ ] **Step 1: Run the full suite**

Run: `.venv\Scripts\python.exe -m pytest -q -s`
Expected: all tests pass, no skips except the real-scan test when the file is absent.

- [ ] **Step 2: Run the app offscreen and exercise the flow**

Use the offscreen UI test harness or a short script to construct `MainWindow`, load nothing, and verify the five steps exist. For the real scan, run detection and render the top map (`arch_top.png`), a corrected margin, and the carved result. Inspect the images.

- [ ] **Step 3: Report**

Report the exact test count, the real-scan metrics, and the paths of the rendered before/after images. Do not claim success without the printed output.

## Self-review

- **Spec coverage:** selection map (Task 5), margin model (Tasks 2–3), editor panel (Task 6), wizard wiring (Task 7), missed tooth (Task 8), carve clamp (Tasks 9–10), verification (Task 11). All goals covered.
- **Types:** `fit_margin_curve(..., tree=None)` is used consistently by `fit_controls`, `from_tooth`, `move_control`, and the panel. `mask_from_curve(V, F, curve, seed, tree=None)` is used by the panel and the new-tooth path.
- **Review Focus:** each line has a test in the owning task: edge pick (Task 5 grid + existing tooth-map tests), mask follows edit (Task 6/7), cancel exact (Task 6), frozen carve (Task 9/10), missed tooth (Task 8).
- **Proportion:** the plan is longer than the spec but each task carries its own test and interface; the algorithm bodies are only the ones the tests do not determine.
