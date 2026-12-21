# Margin editor — design

Date: 2026-12-04
Status: awaiting approval
Scope: increment 1 of the margin screen (see "Staging")

## Intent

The detector gives every tooth one closed margin curve, derived from the
concave sulcus ring. It is good, but it is a curvature threshold, so it is
accurate to roughly ±0.3 mm — not to the accuracy a clinician would accept
unseen. The carve engine cuts a groove *around* that curve, so an error in the
curve is cut into the model.

The margin screen exists so the lab can look at each auto margin and correct it
before the cut. It is not a drawing tool: the default state is the auto margin,
kept.

## Goals

- Review every selected tooth's margin, one at a time, on the real surface.
- Correct a margin by moving, adding and deleting control points; the curve
  re-fits through them and stays on the surface.
- Nudge the whole loop up/down the crown wall, reported in mm.
- Restore one tooth's auto margin, or abandon all edits.
- Pass the corrected curves to the existing carve unchanged.

## Non-goals

- Scan brush (APP_SPEC §10) — separate feature, separate increment.
- `Yeni Diş Belirle` (create a tooth the detector missed) — needs a different
  interaction and a different data path; later.
- `Sınırları Baştan Çiz` (draw a whole boundary from scratch) — later.
- Any change to detection, carve, naming, save or the result view.
- Redo history beyond one level; no persistent undo across sessions.

## Anti-goals

- A margin point may never leave the surface. Every point is snapped to a mesh
  vertex, exactly as detection does.
- Fewer than three control points may never exist (no closed curve).
- An abandoned edit must restore the detected curve exactly, not approximately.
- The screen must never block the UI: no re-fit may run on the UI thread at
  interactive latency.

## Constraints

- `carve_sulcus(V, F, curve, tooth=mask, ...)` already consumes a `(k,3)` closed
  polyline; nothing downstream changes.
- `fit_margin_curve` = Catmull-Rom → arc-length resample → snap to nearest
  vertex. It is the one fitting path, shared with detection.
- **Measured:** `fit_margin_curve` costs **113 ms** because `snap_to_surface`
  rebuilds a `cKDTree` over all 365 913 vertices per call. Reusing one tree
  costs **0.37 ms**. A drag at 113 ms is 9 fps; at 0.37 ms it is free.
  → `snap_to_surface(..., tree=None)` and `fit_margin_curve(..., tree=None)`
  gain an optional cached tree. Non-breaking.
- The viewer already separates a click from a drag (`_on_release` compares
  press and release against `startDragDistance`). Drag handling extends that
  mechanism rather than replacing it.

## Approaches

| | What | Trade-off |
|---|---|---|
| **A** | Drag editor, staged: editing model + click-to-place first, then a drag layer on the same model | Ships a correct, tested editor early; drag is additive |
| B | Click-to-place only | Fastest, fully testable, but visibly not the reference |
| C | Review only | Cheapest; cannot correct anything, so the screen has no purpose |

**Chosen: A**, staged. The model is the bulk of the work and both stages need
it; the drag layer is a thin press/move/release handler on top. C was rejected
because a wrong margin would stay wrong, which is the screen's whole purpose.

**Staging**

1. **This increment:** model, step navigation, handles, click-to-place
   (select a handle, then click the surface), add/delete, ±mm shift, reset,
   undo, `Tamam`/`Vazgeç`, i18n, tests.
2. **Next increment:** replace click-to-place with real drag
   (press → move → release), leaving the model and tests untouched.

## Design

### Editing model — `app/core/margin_edit.py` (new, no Qt)

```python
@dataclass
class MarginEdit:
    index: int                 # tooth number, 1-based
    controls: np.ndarray       # (k,3) on the surface, k >= 3
    curve: np.ndarray          # (m,3) fitted through controls, on the surface
    auto_controls: np.ndarray  # the detected state, for reset
    auto_curve: np.ndarray
    history: list[np.ndarray]  # control sets, for undo
```

Pure functions (all take `V` and a cached `tree`):

- `from_tooth(tooth, V, count=8, tree=None)` — arc-length spaced control points
  from a detected curve; the curve is re-fitted through them so the stored
  curve and controls agree from the first frame.
- `move_control(edit, i, point, V, tree)` — snap `point` to the nearest vertex,
  re-fit. Clamps instead of raising when the point is far from the surface.
- `add_control(edit, position, V, tree)` — insert on the curve at the position
  nearest `position`, so an added point does not deform the margin.
- `remove_control(edit, i)` — refuse at `len(controls) == 3`.
- `shift(edit, mm, V, tree)` — move every control radially (in the curve's
  best-fit plane) about the loop centroid, then re-fit. On a convex crown this
  walks the loop down (negative) or up (positive) the wall. *Call:* the spec's
  `+ / −` says "shift the whole line", which is ambiguous; radial is the only
  reading that keeps the line on the surface.
- `reset(edit)` — restore `auto_controls` / `auto_curve`.
- `push_history(edit)` / `undo(edit)` — depth 20.

Each mutator returns a **new** `MarginEdit` (frozen-ish value semantics) so the
UI can compare before/after and tests need no fixtures with shared state.

### Navigation — `app/ui/page_kole.py`

The page becomes three explicit steps; step 2 (select) and step 3 (format)
keep their widgets, each wrapped in its own `QWidget` so one step shows at a
time. Step 2's `Devam` appears once at least one tooth is selected.

```
select ──Devam──▶ margins ──Devam──▶ format/depth ──Kole aç──▶ result
         ◀─Geri──          ◀─Geri──
```

**Single source of truth:** each entry of `self.teeth` gains `"controls"` and
`"auto_curve"`. The margin step edits that dict in place, so `Devam` has
nothing to "apply" and `_start_carve` needs no change — it already reads
`tooth["curve"]`.

`Vazgeç` restores every edited entry from `auto_curve`/`auto_controls`.

### Margin screen — `app/ui/margin_editor.py` (new QWidget panel, no VTK)

- `◀ Diş 3 / 11 ▶` — active tooth; also selectable by clicking another
  selected tooth in the view.
- `Nokta ekle` / `Nokta sil` — toggles a one-shot mode; the next surface click
  adds a point on the curve, or deletes the nearest control.
- `− 0.1 mm` / `+ 0.1 mm` and a readout of the accumulated shift.
- `Geri al` (undo), `Sıfırla` (this tooth's auto margin).
- `Tamam` (accept this tooth, next tooth) / `Vazgeç` (abandon all edits).
- All labels via `t()`; ~12 new keys in `tr.json` and `en.json`.

### Viewer — `app/ui/viewer.py`

- `show_handles(points, name)` — one `add_points(render_points_as_spheres=True)`
  actor per active tooth.
- `set_margin_mode(enabled)` + `handle_grabbed(index)` / `handle_move_requested(point)`
  signals, using the existing press/release discrimination. Increment 1 uses
  `surface_picked` for click-to-place, so the drag hooks are added in
  increment 2.
- Active tooth: blue fill (`show_region`) + thick orange curve; other selected
  teeth: thin curve only. This is the visual language of APP_SPEC §9.

### Where the cursor → surface resolution lives

Increment 1 uses the existing `surface_picked` (full pick, reliable). Increment
2 ray-casts per mouse move; if a cell pick costs more than ~8 ms on the real
scan, fall back to intersecting the screen ray with a plane through the handle
and snapping that point to the surface. *Left to the builder, measured, not
guessed.*

## What is left to the builder

- Exact handle size and pick tolerance in pixels/mm (start: 14 px sphere,
  2.5 mm grab radius; tune on the real scan).
- Whether `Sıfırla` is per tooth or all — start per tooth.
- Panel wording in Turkish (the spec's labels are a guide, not a mandate).

## Tests

- `tests/test_margin_edit.py` — controls evenly spaced and on surface; move
  keeps the curve on the surface; add does not deform the curve; remove
  refuses below 3; shift moves the loop by the requested mm and stays on the
  surface; reset is byte-identical to the auto state; undo restores the
  previous control set.
- `tests/test_ui_smoke.py` — select → margins → format transitions; one active
  tooth at a time; adding a point changes `self.teeth[i]["curve"]`; `Vazgeç`
  restores it; `Tamam` keeps it; carve receives the edited curve.
- Existing per-tooth invariants must still hold: the curve is a closed loop on
  the surface, and `region_outline(F, mask)` has one loop.
