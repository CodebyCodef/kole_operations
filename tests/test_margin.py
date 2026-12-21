"""Margin curves: spline fit, resampling and snapping.

The invariant that matters for the carve engine is that every point of the
finished curve sits *on the surface*. A curve floating above or below the mesh
produces a groove of the wrong depth, so the snap step is tested directly.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from app.core.margin import (catmull_rom_closed, fit_margin_curve,
                             resample_closed, snap_to_surface)


def circle(radius: float = 5.0, n: int = 12) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack((radius * np.cos(t), radius * np.sin(t), np.zeros(n)))


def test_spline_rejects_two_points():
    with pytest.raises(ValueError, match="at least 3"):
        catmull_rom_closed(np.zeros((2, 3)))


def test_spline_sample_count_is_exact():
    out = catmull_rom_closed(circle(n=8), samples_per_segment=5)
    assert out.shape == (40, 3)


def test_spline_passes_through_its_control_points():
    """Catmull-Rom is interpolating: at t=0 each segment equals P[i]."""
    control = circle(n=8)
    out = catmull_rom_closed(control, samples_per_segment=7)
    sampled = out[::7]
    assert np.allclose(sampled, control, atol=1e-9)


def test_resample_gives_constant_spacing():
    dense = catmull_rom_closed(circle(n=24), samples_per_segment=20)
    out = resample_closed(dense, spacing_mm=0.5)

    gaps = np.linalg.norm(np.diff(np.vstack((out, out[0])), axis=0), axis=1)
    assert gaps.std() < 0.15 * gaps.mean()
    assert gaps.mean() == pytest.approx(0.5, rel=0.2)


def test_resample_rejects_degenerate_input():
    with pytest.raises(ValueError):
        resample_closed(np.zeros((5, 3)))
    with pytest.raises(ValueError):
        resample_closed(circle(n=8), spacing_mm=0)


def test_snap_moves_points_exactly_onto_vertices():
    m = trimesh.creation.icosphere(subdivisions=2, radius=6.0)
    V = np.asarray(m.vertices, np.float64)
    off = V[:20] + np.array([0.01, 0.0, 0.0])

    snapped = snap_to_surface(off, V)
    d = np.linalg.norm(snapped[:, None, :] - V[None, :, :], axis=2).min(axis=1)
    assert d.max() < 1e-9, "every snapped point must coincide with a vertex"


def test_snap_refuses_points_far_from_the_surface():
    m = trimesh.creation.icosphere(subdivisions=1, radius=4.0)
    V = np.asarray(m.vertices, np.float64)
    far = V[:4] + np.array([0.0, 0.0, 50.0])

    with pytest.raises(ValueError, match="off the surface"):
        snap_to_surface(far, V, max_snap_mm=2.0)


def test_fit_margin_curve_lands_on_the_surface():
    from scipy.spatial import cKDTree

    m = trimesh.creation.icosphere(subdivisions=3, radius=9.0)
    V = np.asarray(m.vertices, np.float64)

    # control points just off the equator, roughly on the sphere
    control = circle(radius=9.0, n=10) * np.array([1.0, 1.0, 0.0])
    curve = fit_margin_curve(control, V)

    assert len(curve) >= 8
    dist, _ = cKDTree(V).query(curve)
    assert dist.max() < 1e-9, "every curve point must sit on a mesh vertex"
    # and it is a closed ring, so the last point is within one spacing of the first
    step = np.linalg.norm(curve[0] - curve[-1])
    assert step < 1.5


def test_cached_tree_gives_the_same_curve_as_a_fresh_tree():
    from scipy.spatial import cKDTree

    m = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    V = np.asarray(m.vertices, np.float64)
    control = circle(radius=10.0, n=12)

    fresh = fit_margin_curve(control, V)
    cached = fit_margin_curve(control, V, tree=cKDTree(V))
    assert np.array_equal(fresh, cached)
