"""Margin curves: fitting, resampling and snapping to the surface.

The product's editor lets the user drag a boundary point and the whole line
re-fits around it. That is a Catmull-Rom spline through the control points,
sampled finely, then projected back onto the mesh. All three steps live here so
the editor and the automatic path use the same code.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

__all__ = ["catmull_rom_closed", "resample_closed", "snap_to_surface", "fit_margin_curve"]


def _circle_through_three(P: np.ndarray, samples_per_segment: int) -> np.ndarray:
    """Sample the unique circle through three points, following P0->P1->P2.

    A closed Catmull-Rom needs a distinct point on each side to estimate a
    tangent. With only three controls the neighbours coincide, the tangents
    become parallel, and the last segment cuts a chord through the crown. The
    circumcircle is the natural closed curve through exactly three points.
    """
    P = np.asarray(P, np.float64)
    centre = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - centre, full_matrices=False)
    x_axis, y_axis = vt[0], vt[1]
    local = (P - centre) @ np.column_stack((x_axis, y_axis))

    ax, ay = local[0]
    bx, by = local[1]
    cx, cy = local[2]
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) <= 1e-12:
        raise ValueError("three control points are collinear")

    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    radius = float(np.hypot(ax - ux, ay - uy))
    theta = np.arctan2(local[:, 1] - uy, local[:, 0] - ux)

    # Sign of the polygon's signed area chooses the sweeping direction so the
    # sampled arcs visit P0 -> P1 -> P2 in the caller's order.
    sign = 1.0 if (bx - ax) * (cy - ay) - (cx - ax) * (by - ay) >= 0.0 else -1.0
    t = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)
    basis = np.vstack((x_axis, y_axis))
    out = np.empty((3 * samples_per_segment, 3), np.float64)

    for i in range(3):
        start = theta[i]
        delta = theta[(i + 1) % 3] - start
        if sign > 0.0:
            while delta <= 0.0:
                delta += 2.0 * np.pi
            while delta > 2.0 * np.pi:
                delta -= 2.0 * np.pi
        else:
            while delta >= 0.0:
                delta -= 2.0 * np.pi
            while delta < -2.0 * np.pi:
                delta += 2.0 * np.pi
        angle = start + delta * t
        ring = np.column_stack((ux + radius * np.cos(angle),
                                uy + radius * np.sin(angle)))
        out[i * samples_per_segment:(i + 1) * samples_per_segment] = (
            centre + ring @ basis
        )
    return out


def catmull_rom_closed(points: np.ndarray, samples_per_segment: int = 12,
                       alpha: float = 0.5) -> np.ndarray:
    """Closed Catmull-Rom spline through ``points``.

    Uses centripetal parameterization (``alpha=0.5``) so a segment with a long
    gap between sparse controls does not loop or overshoot through the middle
    of the crown. The uniform version (``alpha=0``) is kept available for
    comparison, but centripetal is what the editor needs when the user deletes
    handles and the remaining spacing becomes uneven.

    Exactly three controls are fitted with their circumcircle; a cyclic
    Catmull-Rom cannot estimate tangents from fewer than four distinct points.

    Returns ``len(points) * samples_per_segment`` samples, no duplicated closing
    point. Raises if fewer than three control points are given -- two points do
    not define a closed curve.
    """
    P = np.asarray(points, dtype=np.float64)
    if len(P) < 3:
        raise ValueError("a closed curve needs at least 3 control points")
    if samples_per_segment < 1:
        raise ValueError("samples_per_segment must be >= 1")
    if len(P) == 3:
        try:
            return _circle_through_three(P, samples_per_segment)
        except ValueError:
            pass  # collinear: fall through to the spline's degenerate guard

    u = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)
    n = len(P)
    out = np.empty((n * samples_per_segment, 3), dtype=np.float64)
    eps = 1e-9

    for i in range(n):
        p0, p1, p2, p3 = P[(i - 1) % n], P[i], P[(i + 1) % n], P[(i + 2) % n]
        d1 = max(float(np.linalg.norm(p1 - p0)), eps)
        d2 = max(float(np.linalg.norm(p2 - p1)), eps)
        d3 = max(float(np.linalg.norm(p3 - p2)), eps)
        t0 = 0.0
        t1 = d1 ** alpha
        t2 = t1 + d2 ** alpha
        t3 = t2 + d3 ** alpha
        if t2 - t1 <= eps:
            out[i * samples_per_segment:(i + 1) * samples_per_segment] = p1
            continue

        t = (t1 + (t2 - t1) * u)[:, None]
        a1 = ((t1 - t) / (t1 - t0)) * p0 + ((t - t0) / (t1 - t0)) * p1
        a2 = ((t2 - t) / (t2 - t1)) * p1 + ((t - t1) / (t2 - t1)) * p2
        a3 = ((t3 - t) / (t3 - t2)) * p2 + ((t - t2) / (t3 - t2)) * p3
        b1 = ((t2 - t) / (t2 - t0)) * a1 + ((t - t0) / (t2 - t0)) * a2
        b2 = ((t3 - t) / (t3 - t1)) * a2 + ((t - t1) / (t3 - t1)) * a3
        out[i * samples_per_segment:(i + 1) * samples_per_segment] = (
            ((t2 - t) / (t2 - t1)) * b1 + ((t - t1) / (t2 - t1)) * b2
        )
    return out


def resample_closed(points: np.ndarray, spacing_mm: float = 0.2) -> np.ndarray:
    """Resample a closed polyline at a roughly constant arc-length spacing."""
    P = np.asarray(points, dtype=np.float64)
    if len(P) < 3:
        raise ValueError("need at least 3 points to resample a closed curve")

    closed = np.vstack((P, P[0]))
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    total = float(seg.sum())
    if total <= 0:
        raise ValueError("curve has zero length")
    if spacing_mm <= 0:
        raise ValueError("spacing must be positive")

    count = max(3, int(round(total / spacing_mm)))
    target = np.linspace(0.0, total, count, endpoint=False)
    cumulative = np.concatenate(([0.0], np.cumsum(seg)))

    x = np.interp(target, cumulative, closed[:, 0])
    y = np.interp(target, cumulative, closed[:, 1])
    z = np.interp(target, cumulative, closed[:, 2])
    return np.column_stack((x, y, z))


def snap_to_surface(points: np.ndarray, V: np.ndarray,
                    max_snap_mm: float = 2.0,
                    tree: cKDTree | None = None) -> np.ndarray:
    """Move each point onto the nearest mesh vertex.

    Nearest *vertex* rather than nearest triangle point: the carve engine seeds
    from vertices anyway, so this keeps the curve and the displacement field
    consistent with each other. Points further than ``max_snap_mm`` raise,
    because a curve that jumps that far is a bug in the caller, not noise.

    ``tree`` may be a prebuilt KD-tree over ``V``. A drag re-fits the curve on
    every pointer move; rebuilding the tree for a 365k-vertex scan costs ~113 ms
    per call, while reusing one costs ~0.4 ms.
    """
    P = np.asarray(points, dtype=np.float64)
    if tree is None:
        tree = cKDTree(np.asarray(V, np.float64))
    dist, idx = tree.query(P)
    if float(dist.max()) > max_snap_mm:
        raise ValueError(
            f"curve point is {dist.max():.2f} mm off the surface "
            f"(limit {max_snap_mm} mm)"
        )
    return np.asarray(V, np.float64)[idx]


def fit_margin_curve(control_points: np.ndarray, V: np.ndarray,
                     spacing_mm: float = 0.35,
                     tree: cKDTree | None = None,
                     max_snap_mm: float = 2.0) -> np.ndarray:
    """Control points -> closed spline -> constant spacing -> on-surface.

    ``tree`` is forwarded to :func:`snap_to_surface` so interactive edits can
    reuse one spatial index instead of building a new one per call. The editing
    path allows a larger snap limit than detection: a sparse control polygon
    (three or four points) cuts the corner of a curved crown, and the snap is
    what brings that chord back onto the surface.
    """
    spline = catmull_rom_closed(control_points, samples_per_segment=10)
    dense = resample_closed(spline, spacing_mm=min(spacing_mm, 0.5))
    return snap_to_surface(dense, V, max_snap_mm=max_snap_mm, tree=tree)
