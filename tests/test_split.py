"""Tests for the plane split."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from app.core.split import plane_frame, split_mesh


def sphere(radius: float = 10.0, subdivisions: int = 4):
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int32)


def volume(V, F):
    return abs(trimesh.Trimesh(V, F, process=False).volume)


def test_plane_defaults_to_centroid_perpendicular_to_long_axis():
    V, _ = sphere()
    origin, normal = plane_frame(V)
    assert np.allclose(origin, V.mean(axis=0), atol=1e-9)
    assert np.allclose(np.abs(normal), [1, 0, 0]), "the icosphere is widest in x"


def test_split_produces_two_watertight_halves():
    V, F = sphere()
    origin, normal = plane_frame(V, position=0.0)

    (V1, F1), (V2, F2) = split_mesh(V, F, origin, normal)
    m1 = trimesh.Trimesh(V1, F1, process=False)
    m2 = trimesh.Trimesh(V2, F2, process=False)

    print("\n  halves: %d / %d faces | watertight %s / %s | volume %.1f + %.1f = %.1f"
          % (len(F1), len(F2), m1.is_watertight, m2.is_watertight,
             m1.volume, m2.volume, m1.volume + m2.volume))

    assert m1.is_watertight, "part 1 must be capped"
    assert m2.is_watertight, "part 2 must be capped"
    assert m1.volume == pytest.approx(m2.volume, rel=0.02)
    assert m1.volume + m2.volume == pytest.approx(volume(V, F), rel=0.01)


def test_split_respects_plane_position():
    V, F = sphere()
    origin, normal = plane_frame(V, position=4.0)     # 60% of the radius
    (V1, F1), (V2, F2) = split_mesh(V, F, origin, normal)

    v1 = volume(V1, F1)
    v2 = volume(V2, F2)
    print("\n  off-centre cut: %.1f / %.1f" % (v1, v2))
    assert v1 < v2, "the plane moved toward +x, so that side must be smaller"
    assert v1 + v2 == pytest.approx(volume(V, F), rel=0.01)


def test_plane_missing_the_design_raises():
    V, F = sphere()
    origin, normal = plane_frame(V, position=999.0)
    with pytest.raises(ValueError):
        split_mesh(V, F, origin, normal)


def test_zero_normal_is_rejected():
    V, F = sphere()
    with pytest.raises(ValueError):
        split_mesh(V, F, np.zeros(3), np.zeros(3))
