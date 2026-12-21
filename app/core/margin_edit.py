"""Editable margin curves and the protected region they enclose.

The detector gives one closed curve per tooth. A clinician needs to correct
that curve before it is cut: move one point, add or delete a point, nudge the
whole loop up or down the crown wall, or smooth a jagged line. Every operation
here returns a new :class:`MarginEdit`; the caller never has to reason about
shared mutable state.

The other half of the contract is :func:`mask_from_curve`. The carve engine
freezes a vertex mask and cuts outside it, so the mask must always be the
region enclosed by the visible line. Recomputing it after every edit is what
keeps the line the user sees and the zone the engine protects the same thing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .geometry import edge_graph, nearest_vertices, vertex_normals
from .margin import fit_margin_curve

__all__ = [
    "MarginEdit",
    "from_tooth",
    "fit_controls",
    "controls_are_even",
    "move_control",
    "add_control",
    "remove_control",
    "shift",
    "smooth",
    "reset",
    "undo",
    "mask_from_curve",
]

#: A tooth is a few thousand vertices on a real arch. A flood that grows past
#: this is a leak through an open curve, not a tooth; the caller keeps the old
#: mask rather than freezing half the scan.
MAX_TOOTH_MASK = 60_000

#: Number of control sets kept for one-level (actually depth-20) undo.
HISTORY_DEPTH = 20


@dataclass
class MarginEdit:
    """One tooth's editable margin.

    ``controls`` are the points the user can grab. ``curve`` is the fitted,
    densely sampled line and is what the carve consumes. ``auto_*`` hold the
    detected state so reset and cancel are exact. ``history`` stores previous
    ``(controls, curve)`` snapshots so undo needs no mesh.
    """

    index: int
    controls: np.ndarray
    curve: np.ndarray
    auto_controls: np.ndarray
    auto_curve: np.ndarray
    history: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)


# ------------------------------------------------------------------ helpers
def _copy(edit: MarginEdit) -> MarginEdit:
    return MarginEdit(
        index=edit.index,
        controls=edit.controls.copy(),
        curve=edit.curve.copy(),
        auto_controls=edit.auto_controls.copy(),
        auto_curve=edit.auto_curve.copy(),
        history=[(c.copy(), v.copy()) for c, v in edit.history],
    )


def _push(edit: MarginEdit) -> MarginEdit:
    out = _copy(edit)
    out.history.append((edit.controls.copy(), edit.curve.copy()))
    out.history = out.history[-HISTORY_DEPTH:]
    return out


def _snap(point: np.ndarray, V: np.ndarray,
          tree: cKDTree | None) -> np.ndarray:
    """Nearest surface vertex, clamped rather than rejected."""
    point = np.asarray(point, np.float64).reshape(3)
    if tree is not None:
        _, idx = tree.query(point)
        return np.asarray(V, np.float64)[int(idx)]
    _, idx = cKDTree(V).query(point)
    return np.asarray(V, np.float64)[int(idx)]


def _even_controls(curve: np.ndarray, count: int) -> np.ndarray:
    """Pick ``count`` curve points at roughly equal arc length."""
    P = np.asarray(curve, np.float64)
    if len(P) < 3:
        raise ValueError("a margin needs at least three points")
    if count < 3:
        raise ValueError("a margin needs at least three control points")
    count = min(int(count), len(P))
    if count == len(P):
        return P.copy()

    closed = np.vstack((P, P[0]))
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(seg)]
    total = float(cumulative[-1])
    targets = np.linspace(0.0, total, count, endpoint=False)

    used: set[int] = set()
    picked: list[int] = []
    for target in targets:
        i = int(np.searchsorted(cumulative, target, side="right") - 1)
        i = min(max(i, 0), len(P) - 1)
        # Keep points unique; a tiny forward search is enough because the
        # targets are at least one average edge apart.
        for step in range(len(P)):
            j = (i + step) % len(P)
            if j not in used:
                i = j
                break
        used.add(i)
        picked.append(i)
    return P[np.asarray(picked, np.int64)].copy()


def controls_are_even(controls: np.ndarray, tolerance: float = 0.35) -> bool:
    """True when the cyclic control spacing varies by at most ``tolerance``."""
    P = np.asarray(controls, np.float64)
    if len(P) < 3:
        return False
    gaps = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
    lo, hi = float(gaps.min()), float(gaps.max())
    if lo <= 1e-12:
        return False
    return hi / lo <= 1.0 + float(tolerance)


def _plane_axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Best-fit plane basis and normal for a closed loop."""
    centred = np.asarray(points, np.float64) - np.mean(points, axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return vt[0], vt[1], vt[2]


def _sort_by_angle(points: np.ndarray) -> np.ndarray:
    """Order a loop's points around its own centroid."""
    P = np.asarray(points, np.float64)
    centre = P.mean(axis=0)
    x, y, _ = _plane_axes(P)
    local = P - centre
    angle = np.arctan2(local @ y, local @ x)
    return P[np.argsort(angle)]


# ------------------------------------------------------------------ construct
def fit_controls(controls: np.ndarray, V: np.ndarray,
                 tree: cKDTree | None = None,
                 spacing_mm: float = 0.35,
                 max_snap_mm: float = 6.0) -> np.ndarray:
    """Fit a closed, on-surface curve through ``controls``."""
    return fit_margin_curve(np.asarray(controls, np.float64), V,
                            spacing_mm=spacing_mm, tree=tree,
                            max_snap_mm=max_snap_mm)


def from_tooth(tooth, V: np.ndarray, count: int = 8,
               tree: cKDTree | None = None) -> MarginEdit:
    """Build an editable margin from a detected tooth."""
    curve = np.asarray(tooth.curve, np.float64)
    controls = _even_controls(curve, count)
    # Detection curves are already vertex-sampled, but a caller (tests, a
    # future importer) may hand us an analytic loop. Snap so the handle is
    # always a real surface vertex.
    controls = np.vstack([_snap(p, V, tree) for p in controls])
    fitted = fit_controls(controls, V, tree=tree)
    return MarginEdit(
        index=int(tooth.index),
        controls=controls,
        curve=fitted,
        auto_controls=controls.copy(),
        auto_curve=fitted.copy(),
        history=[],
    )


# --------------------------------------------------------------------- edits
def move_control(edit: MarginEdit, i: int, point: np.ndarray, V: np.ndarray,
                 tree: cKDTree | None = None) -> MarginEdit:
    """Move control ``i`` to the nearest surface vertex and re-fit."""
    if not 0 <= i < len(edit.controls):
        raise IndexError("control index out of range")
    out = _push(edit)
    out.controls[i] = _snap(point, V, tree)
    out.curve = fit_controls(out.controls, V, tree=tree)
    return out


def add_control(edit: MarginEdit, position: np.ndarray, V: np.ndarray,
                tree: cKDTree | None = None) -> MarginEdit:
    """Insert a point on the line without moving the line.

    The new point is snapped and inserted in cyclic order around the loop's
    centroid. The existing fitted curve is kept: adding a handle is not an
    edit to the boundary. The next move of that handle re-fits through it.
    """
    snapped = _snap(position, V, tree)
    controls = np.vstack((edit.controls, snapped))
    controls = _sort_by_angle(controls)
    out = _push(edit)
    out.controls = controls
    out.curve = edit.curve.copy()
    return out


def remove_control(edit: MarginEdit, i: int, V: np.ndarray,
                   tree: cKDTree | None = None) -> MarginEdit:
    """Delete control ``i``; refuse to leave fewer than three."""
    if len(edit.controls) <= 3:
        raise ValueError("a closed margin needs at least three controls")
    if not 0 <= i < len(edit.controls):
        raise IndexError("control index out of range")
    out = _push(edit)
    out.controls = np.delete(edit.controls, i, axis=0)
    out.curve = fit_controls(out.controls, V, tree=tree)
    return out


def shift(edit: MarginEdit, mm: float, V: np.ndarray,
          tree: cKDTree | None = None,
          occlusal: np.ndarray | None = None) -> MarginEdit:
    """Move the whole loop along the surface, normal to the line.

    Positive is outward (towards the gum / away from the occlusal centre);
    negative is inward. ``occlusal`` is the direction from the margin centre
    towards the biting surface; the caller should pass
    ``tooth.center - controls.mean(axis=0)`` so the sign stays stable after a
    loop has already been moved. When omitted, the loop's best-fit normal is
    used as a fallback.

    The direction is the crown-wall direction crossed with the local tangent,
    so the move follows the wall instead of lifting the line off it. Every
    moved point is snapped back to a vertex.
    """
    controls = np.asarray(edit.controls, np.float64)
    centre = controls.mean(axis=0)
    if occlusal is None:
        _, _, occlusal = _plane_axes(controls)
    occlusal = np.asarray(occlusal, np.float64).reshape(3)
    olen = float(np.linalg.norm(occlusal))
    if olen > 1e-12:
        occlusal = occlusal / olen

    moved = controls.copy()
    for i in range(len(controls)):
        tangent = controls[(i + 1) % len(controls)] - controls[i - 1]
        length = float(np.linalg.norm(tangent))
        if length <= 1e-12:
            continue
        tangent /= length

        # The crown wall's outward normal is roughly radial from the loop
        # centre; crossing it with the line tangent gives the in-surface
        # direction normal to the margin. Moving along that walks the line up
        # or down the wall instead of lifting it off the surface.
        surface = controls[i] - centre
        slen = float(np.linalg.norm(surface))
        if slen <= 1e-12:
            continue
        surface /= slen
        direction = np.cross(surface, tangent)
        dlen = float(np.linalg.norm(direction))
        if dlen <= 1e-12:
            continue
        direction /= dlen

        # The best-fit plane normally points occlusally. Positive `mm` must
        # move away from that direction (towards the gum).
        if np.dot(direction, occlusal) > 0.0:
            direction = -direction
        moved[i] = _snap(controls[i] + direction * float(mm), V, tree)

    out = _push(edit)
    out.controls = moved
    out.curve = fit_controls(out.controls, V, tree=tree)
    return out


def smooth(edit: MarginEdit, V: np.ndarray, iterations: int = 1,
           tree: cKDTree | None = None) -> MarginEdit:
    """Even out a jagged line without shrinking the loop.

    Runs a Taubin (lambda/mu) pass on the dense curve, resamples the same
    number of controls from the result, and re-fits. Taubin's negative step is
    what keeps a plain Laplacian from pulling the margin inward.
    """
    if iterations <= 0:
        return _copy(edit)
    P = np.asarray(edit.curve, np.float64).copy()
    for _ in range(int(iterations)):
        for factor in (0.5, -0.53):
            mean = 0.5 * (np.roll(P, 1, axis=0) + np.roll(P, -1, axis=0))
            P += factor * (mean - P)

    controls = _even_controls(P, len(edit.controls))
    controls = np.vstack([_snap(p, V, tree) for p in controls])
    out = _push(edit)
    out.controls = controls
    out.curve = fit_controls(out.controls, V, tree=tree)
    return out


def reset(edit: MarginEdit) -> MarginEdit:
    """Restore the detected state exactly."""
    out = _copy(edit)
    out.controls = edit.auto_controls.copy()
    out.curve = edit.auto_curve.copy()
    out.history.clear()
    return out


def undo(edit: MarginEdit) -> MarginEdit:
    """Restore the last control/curve snapshot, or return an unchanged copy."""
    out = _copy(edit)
    if not out.history:
        return out
    controls, curve = out.history.pop()
    out.controls = controls
    out.curve = curve
    return out


# ----------------------------------------------------------------------- mask
def mask_from_curve(V: np.ndarray, F: np.ndarray, curve: np.ndarray,
                    seed: np.ndarray, tree: cKDTree | None = None,
                    barrier_rings: int = 2,
                    max_vertices: int = MAX_TOOTH_MASK) -> np.ndarray:
    """Vertices enclosed by ``curve`` on the surface.

    The curve vertices (dilated a couple of rings to close sampling gaps) form
    a wall. A flood from the seed cannot cross it, so the result is exactly the
    region the user drew around. A flood larger than ``max_vertices`` is a leak
    through an open curve; it returns an empty mask so the caller can keep the
    previous zone instead of freezing half the scan.
    """
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    curve = np.asarray(curve, np.float64)
    out = np.zeros(len(V), bool)
    if len(curve) < 3 or len(V) == 0 or len(F) == 0:
        return out

    graph = edge_graph(V, F).tocsr()
    adjacency = graph.copy()
    adjacency.data[:] = 1.0
    barrier = np.zeros(len(V), bool)
    barrier[nearest_vertices(V, curve)] = True
    for _ in range(max(0, int(barrier_rings))):
        barrier |= adjacency.dot(barrier.astype(np.int8)) > 0

    if tree is None:
        tree = cKDTree(V)
    _, seed_idx = tree.query(np.asarray(seed, np.float64).reshape(3))
    seed_idx = int(seed_idx)
    if barrier[seed_idx]:
        allowed_idx = np.flatnonzero(~barrier)
        if allowed_idx.size == 0:
            return out
        distances = np.linalg.norm(V[allowed_idx] - V[seed_idx], axis=1)
        seed_idx = int(allowed_idx[int(np.argmin(distances))])

    # A breadth-first walk visits only the tooth, not the whole scan. A sparse
    # connected-components call would label every vertex on a 365k mesh.
    seen = np.zeros(len(V), bool)
    queue: deque[int] = deque([seed_idx])
    seen[seed_idx] = True
    count = 1
    while queue:
        v = queue.popleft()
        for u in adjacency.indices[adjacency.indptr[v]:adjacency.indptr[v + 1]]:
            u = int(u)
            if seen[u] or barrier[u]:
                continue
            seen[u] = True
            count += 1
            if count > max_vertices:
                return out
            queue.append(u)
    return seen
