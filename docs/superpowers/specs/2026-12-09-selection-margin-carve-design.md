# Selection, margin correction and carve quality — design

Date: 2026-12-09
Status: approved (direction approved by the user; this document records it)
Scope: Kole Açma flow: tooth selection, margin correction, and the carve quality
that follows them.

## Intent

The reference application (OtoKole AI, walked through in the published
videos) does not make the user hunt for teeth in a rotating 3D scene. It shows
a fixed bird's-eye view of the arch with numbered teeth, then opens a margin
screen where the detected boundary can be corrected before the cut. Your local
rebuild detects teeth, but selection is free-orbit 3D clicking, margins cannot
be edited at all, and the carve engine can leave inverted triangles.

This change closes those three gaps in the order the user asked for:

1. select teeth on a fixed top-down "2D" view of the scan;
2. correct the margin and therefore the protected zone with editable lines;
3. make the carved result printable and clinically clean.

## Goals

- A fixed top-down orthographic selection map. It reads as a 2D image but is
  the real shaded scan, so no separate rasterization path is needed.
- Numbered teeth, a number grid for overlapping teeth, select all, clear, and
  a rescan escape hatch. No tooth is selected by default.
- A margin editor for every selected tooth: visible closed line, draggable /
  click-to-place control points, add and delete points, whole-line inward /
  outward shift in 0.1 mm steps, "fix line" smoothing, reset to the detected
  margin, per-tooth navigation, accept (Tamam) and cancel (Vazgeç).
- The protected tooth mask is recomputed from the edited curve, so the line the
  user sees is the zone the carve protects. A moved line must never leave the
  old mask behind.
- A carve that never inverts a face, never creates an undercut under the
  insertion axis, leaves the tooth and the margin curve frozen, and keeps the
  requested depth on the real scan.
- Draw a missed tooth boundary from scratch (`Yeni Diş Belirle`) so a detector
  miss is recoverable inside the same screen.

## Non-goals

- Scan brush (add / remove / smooth the scan). Separate feature; the reference
  has it, this increment does not.
- Importing a real intraoral photograph. "2D photo" here means the reference
  app's fixed top-down scan map, confirmed with the user.
- Automatic detection accuracy beyond today's detector. Missed teeth are
  handled by `Yeni Diş Belirle`; a new detector is a later project.
- Any change to occlusion, repair or split.
- Server / network behaviour. This build stays local.
- Persistent undo across sessions. Undo is one level per edit plus reset.

## Anti-goals

- A control point may never leave the surface. Every point is snapped to a mesh
  vertex, exactly as detection does.
- Fewer than three controls may never exist.
- An abandoned edit must restore the detected curve exactly.
- The carve may never move a vertex of the protected tooth or of the margin
  curve.
- The UI must not block while a curve is re-fitted or a tooth mask is rebuilt.

## Constraints

- `carve_sulcus(V, F, curve, tooth=mask, ...)` is the contract. It already
  consumes a closed `(k, 3)` polyline and a boolean mask; no downstream change.
- `fit_margin_curve` is the single fitting path (Catmull-Rom → arc-length
  resample → snap). It must accept an optional cached `cKDTree`, because the
  current `snap_to_surface` rebuilds a 365k-vertex tree on every call (measured
  at 113 ms per drag; 0.37 ms with a cached tree).
- The viewer already distinguishes a click from an orbit by comparing press and
  release against `QApplication.startDragDistance()`. The editor extends that
  mechanism instead of replacing it.
- The real regression scan is
  `C:\Users\muham\Downloads\osman bayam UpperJawScan.ply` (365,913 vertices,
  725,401 faces). It is the acceptance case for carve quality.
- Python 3.13, NumPy 2.x, SciPy, trimesh, PySide6 6.8.3, pyvista 0.49.x. No new
  dependency is needed.

## Approaches

### Selection view

| | What | Trade-off |
|---|---|---|
| **A** | Lock the existing VTK viewer to a top-down orthographic camera and reuse surface picking | Same shaded look as the reference, one renderer, no projection code. Must explicitly disable orbit. |
| B | Custom QPainter 2D raster map | True 2D and trivially testable, but loses shading/depth, needs its own projector and pick mapping. |
| C | Keep the free-orbit 3D click view | Cheapest, but it is the current behaviour the user rejected. |

**Chosen: A.** The reference map is a shaded top-down render, and the existing
viewer already resolves a whole tooth per click. B would be a second rendering
stack for no user-visible gain.

The occlusal axis is measured, not assumed: mean area-weighted vertex normal
over all detected crowns, normalised. The camera up vector is the first
principal component of the crown centres projected perpendicular to that axis,
so the arch is horizontal even when the scan file is arbitrarily oriented.

### Margin editing

| | What | Trade-off |
|---|---|---|
| **A** | Control-point editor: 8 arc-length-spaced controls from the auto curve, click to select a handle, click the surface to move it, add/delete, ±mm shift, smooth line | Matches the reference's manual correction; every edit is testable without a display. |
| B | ±mm whole-line shift only | Cheap, but cannot fix a local bulge or a missed corner; not enough for real work. |
| C | Full press-drag-release handles immediately | Truest to the reference, but more event plumbing and harder headless tests. |

**Chosen: A, with C as the next increment.** Click-to-place is the reliable
core; it gives the same result as dragging one point at a time. The drag layer
is a thin press/move/release handler on top of the same model and can be added
without touching it. The design keeps the model API independent of the input
mechanism so C stays additive.

### Protected mask

| | What | Trade-off |
|---|---|---|
| **A** | Recompute the mask by a geodesic flood from the tooth centre, blocked by the edited curve | The line *is* the zone; handles concave and tilted margins; no plane assumption. |
| B | Keep the detected mask | Cheap, but an edited line and the frozen zone disagree; cuts leave a step or cut the tooth. Rejected. |
| C | Point-in-polygon after projection along the occlusal axis | Fast, but fails on undercut walls and on wrapped margins. |

**Chosen: A.** The mask is the connected set of vertices reachable from the
tooth centre without crossing a barrier of curve vertices dilated by two rings
(to close vertex-gaps in the curve). This preserves the one invariant the carve
engine relies on: the boundary of the protected region is the margin curve.

### Carve quality

| | What | Trade-off |
|---|---|---|
| **A** | Keep the displacement engine; add the missing inversion clamp, verify and tune the profile | Small, testable, preserves the golden rule. |
| B | Replace with a local remesh around the curve | Could be prettier, but a much larger algorithm and risk; not justified until A is measured. |
| C | Lower the depth until nothing inverts | Hides the defect and loses clinical depth. Rejected. |

**Chosen: A.** The code's own docstring promises step 6, "any face that still
inverts has its displacement halved, one ring at a time"; the function is
missing and the tests written for it fail. Restore that behaviour, then measure
the real scan. If the surface still reads badly after a correct clamp, a remesh
is a separate, evidence-led project.

## Design

### Wizard

The Kole page becomes five explicit steps, each its own widget inside the
scroll panel:

```
1 Tarama yükle → 2 Diş seç (2D map) → 3 Marjin (3D editor) → 4 Biçim/derinlik → 5 Kontrol/kayıt
```

`Devam` moves forward; `Geri` moves back. `Devam` on step 2 requires at least
one selected tooth. Step 3's `Tamam` keeps the edits and goes to step 4;
`Vazgeç` restores every selected tooth's auto curve and auto mask, then goes
back to step 2. Format and result widgets keep their current behaviour.

**Single source of truth:** each entry of `self.teeth` is a dict with
`index`, `mask`, `curve`, `controls`, `auto_curve`, `auto_mask`. The margin
editor mutates that dict in place (or replaces the entry) so `_start_carve`
needs no change beyond using the new mask and curve.

### 2D selection map — `app/ui/page_kole.py`, `app/ui/viewer.py`

- `Viewer.set_top_view(axis, up, enabled)`
  - enabled: camera position = centre + axis × distance, focal point = centre,
    up = projected arch direction, parallel projection, `enable_image_style()`
    (pan/zoom only, no orbit).
  - disabled: restore `enable_trackball_style()` and perspective.
- The map shows the scan plus numbered badges (`show_labels`) and the selected
  teeth's blue region overlays.
- Clicking a tooth toggles it (existing `_on_pick` + `ToothMap.pick`).
- A `QGridLayout` of checkable number buttons (1..N) mirrors the selection, so
  a tooth whose badge overlaps another can still be selected by number.
- `Tümünü seç`, `Temizle`, `Zor tarama`, `Devam`.

### Margin editor model — `app/core/margin_edit.py` (new, no Qt)

```python
@dataclass
class MarginEdit:
    index: int
    controls: np.ndarray       # (k,3) on the surface, k >= 3
    curve: np.ndarray          # (m,3) fitted through controls, on the surface
    auto_controls: np.ndarray
    auto_curve: np.ndarray
    history: list[np.ndarray]  # previous control sets, max 20

from_tooth(tooth, V, count=8, tree=None) -> MarginEdit
move_control(edit, i, point, V, tree=None) -> MarginEdit
add_control(edit, position, V, tree=None) -> MarginEdit
remove_control(edit, i) -> MarginEdit
shift(edit, mm, V, tree=None) -> MarginEdit
smooth(edit, V, iterations=1, tree=None) -> MarginEdit
reset(edit) -> MarginEdit
push_history(edit) / undo(edit) -> MarginEdit
fit_controls(controls, V, tree=None) -> np.ndarray
```

All mutators return a new `MarginEdit`; shared fixtures cannot leak state.
`shift` moves each control radially in the curve's best-fit plane about the
loop centroid, then snaps. Positive is outward (towards the gum), negative
inward. `smooth` is a periodic Gaussian / moving average on the densely
resampled curve followed by a re-fit, so the auto line's jaggedness is removed
without moving the loop off the surface.

`mask_from_curve(V, F, curve, seed, tree=None) -> np.ndarray`:

1. `graph = edge_graph(V, F)`; `barrier = nearest_vertices(V, curve)`.
2. Dilate `barrier` by two graph rings so a curve point gap cannot leak.
3. Remove barrier vertices; label the remaining graph; return the component
   containing the vertex nearest `seed`.
4. If the seed is inside the barrier, the component is the tooth. If the curve
   is degenerate, return an all-false mask and let the caller keep the old one.

The seed is the original tooth's mask centroid (or `tooth.center`).

### Margin editor UI — `app/ui/margin_editor.py` (new QWidget panel)

- `◀ Diş 3 / 11 ▶` — active tooth; also selectable by clicking another
  selected tooth in the view.
- `Nokta ekle` / `Nokta sil` — one-shot modes; the next surface click inserts a
  control at the nearest curve position, or deletes the nearest control.
- Clicking an existing handle selects it (orange); the next surface click moves
  it there (snapped).
- `− 0.1 mm` / `+ 0.1 mm` and a readout of the accumulated shift.
- `Çizgiyi Düzelt` — smooth the line.
- `Geri al` — undo; `Sıfırla` — this tooth's auto margin.
- `Yeni Diş` — draw a missed tooth: click 3+ surface points, `Bitir` closes the
  loop, creates a tooth entry with a computed mask, and makes it active.
- `Tamam` — accept this tooth, advance to the next; on the last tooth go to
  step 4. `Vazgeç` — restore all auto curves/masks.
- All labels via `t()`; new keys in `tr.json` and `en.json`.

### Viewer — `app/ui/viewer.py`

- `show_handles(points, name, active=None)` — one point-sphere actor per tooth;
  active handle drawn in the selection colour.
- `set_margin_mode(enabled)` — arms handle picking; click detection uses the
  existing press/release discrimination so an orbit is not a click.
- `handle_picked(index)` and `surface_picked(point)` signals feed the panel.
- Active tooth: blue fill + thick orange curve; other selected teeth: thin
  curve only (the visual language of APP_SPEC §9).

### Carve — `app/core/carve.py`

- Restore `_clamp_inversions(V, D, F, graph, max_rings=?)`:
  - `Vc = V + D * scale`; while any face has `dot(face_normal(V), face_normal(Vc)) < 0`,
    halve the scale of the inverted face's vertices and one ring of neighbours;
    freeze vertices whose original displacement is zero (tooth, margin seeds).
  - Return the clamped displacement, never move the tooth or seeds.
- `carve_sulcus` applies the clamp after Taubin and before returning.
- `_profile` stays as is until measured; the clamp is the correctness fix.
- Quality gate on the real scan, tooth 6, 0.3 mm: 0 inverted faces, 0 hidden
  undercut vertices, margin mean depth > 0.02 mm, no relief beyond the radius,
  peak depth within 5% of requested.

### Tests

- `tests/test_margin_edit.py` — controls evenly spaced and on surface; move
  keeps the curve on the surface; add does not deform the curve; remove refuses
  below 3; shift moves outward/inward and stays on the surface; smooth lowers
  the curve's bending energy; reset is byte-identical; undo restores; mask from
  a sphere equator is the correct hemisphere; mask follows an edited loop.
- `tests/test_carve.py` — existing failures become green:
  `test_no_face_inverts_on_a_curved_scan`,
  `test_inversion_clamp_removes_a_forced_fold`,
  `test_real_scan_has_no_undercut_and_no_inverted_faces`.
- `tests/test_ui_smoke.py` — 5-step transitions; top view locks/unlocks; number
  grid toggles; selecting a tooth changes `self.teeth`; moving a handle changes
  `curve` and `mask`; `Vazgeç` restores both; `Tamam` keeps them; carve
  receives the edited curve/mask; `Yeni Diş` creates a tooth.
- Full suite must pass, not just the new tests.

## What is left to the builder

- Exact handle radius and pick tolerance (start: 1.5 mm sphere, 2.0 mm grab
  radius; tune on the real scan).
- Whether `Sıfırla` is per tooth or all — per tooth, as in the existing doc.
- Whether the number grid scrolls or wraps at 14 teeth — wrap, 7 columns.
- Turkish wording of the new labels (the reference's labels are a guide).
- The exact smoothing kernel width for "Çizgiyi Düzelt" — start with one
  periodic 5-tap [1,4,6,4,1]/16 pass and measure on the real margins.

## Anti-goals checked

- No margin point leaves the surface (snap).
- No fewer than three controls (remove refuses).
- Cancel restores auto exactly (stored copies).
- Tooth and margin vertices never move (carve freezes, clamp respects zero).
- UI stays responsive (fitting and mask rebuild on the worker where they can
  exceed a frame; cached tree for interactive edits).
