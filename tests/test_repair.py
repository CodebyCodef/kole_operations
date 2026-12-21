"""Tests for mesh inspection and repair."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from app.core.repair import inspect_mesh, repair_mesh, weld_vertices


def sphere_mesh(radius: float = 10.0, subdivisions: int = 3):
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int32)


def punch_hole(V, F, predicate):
    """Remove every face whose centroid satisfies `predicate`."""
    centroid = V[F].mean(axis=1)
    keep = ~predicate(centroid)
    used = np.unique(F[keep])
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F[keep]].astype(np.int32)


def test_clean_sphere_reports_no_defects():
    V, F = sphere_mesh()
    report = inspect_mesh(V, F)
    print("\n  clean:", report.as_dict())
    assert report.boundary_edges == 0
    assert report.holes == 0
    assert report.is_clean
    assert "temiz" in report.summary()


def test_hole_is_detected_then_repaired():
    V, F = sphere_mesh()
    V, F = punch_hole(V, F, lambda c: c[:, 2] > 7.0)

    before = inspect_mesh(V, F)
    print("\n  before:", before.as_dict())
    assert before.boundary_edges > 0
    assert before.holes >= 1

    V2, F2, after = repair_mesh(V, F, close_large_holes=True, max_hole_edges=5000)
    print("  after :", after.as_dict())
    assert after.boundary_edges == 0
    assert after.holes == 0
    assert after.is_clean
    volume_before = abs(trimesh.Trimesh(V, F, process=False).volume)
    volume_after = abs(trimesh.Trimesh(V2, F2, process=False).volume)
    print("  volume %.1f -> %.1f mm3" % (volume_before, volume_after))
    assert volume_after == pytest.approx(volume_before, rel=0.05)


def test_repair_keeps_the_outer_boundary_open_by_default():
    """A scan's outer border is not a defect; capping it would seal the arch."""
    V, F = sphere_mesh()
    V, F = punch_hole(V, F, lambda c: c[:, 2] > 0.0)     # remove the whole top half

    before = inspect_mesh(V, F)
    assert before.boundary_edges > 0

    _, _, after = repair_mesh(V, F, close_large_holes=False)
    print("\n  after (conservative):", after.as_dict())
    assert after.boundary_edges > 0, "the big opening must survive"


def test_weld_verts_rebuilds_stl_topology():
    V, F = sphere_mesh()
    # STL-style unweld: three loose vertices per triangle
    loose_V = V[F].reshape(-1, 3)
    loose_F = np.arange(len(loose_V), dtype=np.int32).reshape(-1, 3)

    before = inspect_mesh(loose_V, loose_F, count_self_intersections=False)
    print("\n  unwelded:", before.as_dict())
    # a welded STL is still "two manifold" per MeshLab -- every edge simply has
    # one incident face -- so boundary/hole counts are the real signal here
    assert before.holes == len(loose_F)
    assert before.boundary_edges > 0

    welded_V, welded_F = weld_vertices(loose_V, loose_F)
    after = inspect_mesh(welded_V, welded_F, count_self_intersections=False)
    print("  welded  :", after.as_dict())
    assert len(welded_V) == len(V)
    assert after.holes == 0
    assert after.is_clean
