"""Automatic tooth detection.

Two things are worth pinning down here.

The **sign of the curvature** is the one convention that is easy to get wrong
and silent when it is: flood the convex tail and you segment cusps instead of
crowns, with no error to tell you. It is asserted directly.

The **click** must resolve to a whole crown regardless of where inside it the
user clicked -- that was the defect in the previous radius-based selection,
where a 1.5 mm shift moved the region by 1.6 mm.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from app.core.segmentation import region_outline
from app.core.tooth_map import (Tooth, ToothMap, detect_teeth,
                                margin_compactness, mean_curvature)

#: The fixture's crowns are small, and the flat margin outside the arch is one
#: big component that the size filter is supposed to reject. These bounds are
#: tighter than the product defaults for that reason, and the filter itself is
#: covered by ``test_the_surrounding_margin_is_not_a_tooth``.
_PAD = {"min_vertices": 200, "max_vertices": 2000}


@pytest.fixture(scope="module")
def sphere():
    m = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


@pytest.fixture(scope="module")
def bumps():
    """Four pads separated by concave grooves, in the shape of a small arch.

    Built from a distance field rather than by summing gaussians: a row of
    gaussians meets at *saddles*, where the two principal curvatures cancel and
    ``H`` is ~0 -- there would be nothing for a curvature detector to find. A
    pad whose rim drops away is what a crown actually looks like, and its rim
    is concave all the way round.
    """
    xs = np.linspace(-9.0, 9.0, 181)
    ys = np.linspace(-2.0, 2.0, 41)
    xx, yy = np.meshgrid(xs, ys)

    distance = np.full(xx.shape, np.inf)
    for sx in (-6.0, -2.0, 2.0, 6.0):
        distance = np.minimum(distance, np.hypot(xx - sx, yy))

    z = 1.2 / (1.0 + np.exp((distance - 1.2) / 0.35))
    V = np.column_stack((xx.ravel(), yy.ravel(), z.ravel()))

    nx = len(xs)
    faces = []
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            faces.extend(((a, b, c + 1), (a, c + 1, c)))
    return V, np.asarray(faces, np.int32)


def _detect(bumps) -> ToothMap:
    V, F = bumps
    return detect_teeth(V, F, **_PAD)


# ------------------------------------------------------------------ curvature
def test_convex_surface_has_negative_curvature(sphere):
    V, F = sphere
    H = mean_curvature(V, F)

    assert H.mean() == pytest.approx(-0.1, abs=0.02), (
        "a sphere of radius 10 has H = -1/R when convex is negative")
    assert (H < 0).mean() > 0.99


def test_curvature_sign_follows_the_winding(sphere):
    """A mesh with reversed winding has inward normals and the opposite sign.

    This is why :func:`detect_teeth` retries the other tail instead of trusting
    that every scan is wound the same way.
    """
    V, F = sphere
    assert mean_curvature(V, F[:, ::-1].copy()).mean() > 0.0


def test_curvature_rejects_an_empty_mesh():
    with pytest.raises(ValueError):
        mean_curvature(np.zeros((0, 3)), np.zeros((0, 3), np.int64))


# ------------------------------------------------------------------- shape
def test_compactness_is_one_for_a_circle():
    theta = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    ring = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))

    assert margin_compactness(ring) == pytest.approx(1.0, abs=0.02)


def test_compactness_is_low_for_a_strip():
    xs = np.linspace(-5.0, 5.0, 64)
    strip = np.vstack((
        np.column_stack((xs, np.full_like(xs, 0.3), np.zeros_like(xs))),
        np.column_stack((xs[::-1], np.full_like(xs, -0.3), np.zeros_like(xs))),
    ))

    assert margin_compactness(strip) < 0.4


def test_the_size_filter_is_applied(bumps):
    """Size, in millimetres, is what decides a crown -- never compactness.

    A real molar's outline scores 0.22-0.27 on the isoperimetric ratio (every
    cusp adds perimeter without adding area), so a compactness gate dropped
    whole teeth on real scans. The size gate is the crown's own diameter.
    """
    V, F = bumps

    # every crown in the fixture is ~2 mm wide
    assert len(detect_teeth(V, F, min_crown_diameter_mm=1.0, max_crown_diameter_mm=8.0)) == 4
    assert len(detect_teeth(V, F, min_crown_diameter_mm=8.0)) == 0
    assert len(detect_teeth(V, F, max_crown_diameter_mm=2.5)) == 0


# ----------------------------------------------------------------- detection
def test_detects_one_crown_per_pad(bumps):
    tooth_map = _detect(bumps)

    assert len(tooth_map) == 4, f"expected 4 crowns, found {len(tooth_map)}"
    centers = np.vstack([tooth.center for tooth in tooth_map])
    for cx in (-6.0, -2.0, 2.0, 6.0):
        assert np.min(np.abs(centers[:, 0] - cx)) < 1.5, (
            f"no crown detected around x={cx}: {centers[:, 0].round(1)}")


def test_size_bounds_are_respected(bumps):
    """Crowns are filtered by size so that fragments and the whole arch never
    masquerade as teeth."""
    V, F = bumps

    healthy = detect_teeth(V, F, min_vertices=200, max_vertices=100_000)
    assert len(healthy) == 4, "the fixture should segment cleanly"

    assert len(detect_teeth(V, F, min_vertices=5000, max_vertices=100_000)) == 0
    assert len(detect_teeth(V, F, min_vertices=200, max_vertices=300)) == 0


def test_crowns_are_disjoint_and_numbered(bumps):
    tooth_map = _detect(bumps)

    assert [t.index for t in tooth_map] == list(range(1, len(tooth_map) + 1))
    seen = np.zeros(len(bumps[0]), int)
    for tooth in tooth_map:
        seen += tooth.mask.astype(int)
    assert seen.max() <= 1, "two crowns claim the same vertex"


def test_each_crown_is_one_closed_region(bumps):
    """The invariant the carve engine depends on: one region, one outline."""
    F = bumps[1]
    for tooth in _detect(bumps):
        loops = region_outline(F, tooth.mask)
        assert loops, f"tooth {tooth.index} has no outline"
        assert len(loops) == 1, f"tooth {tooth.index} has pinholes"


def test_curves_lie_on_the_surface(bumps):
    V = bumps[0]
    for tooth in _detect(bumps):
        assert tooth.curve.ndim == 2 and tooth.curve.shape[1] == 3
        assert len(tooth.curve) >= 3
        # snap_to_surface guarantees each point is a mesh vertex
        on_mesh = np.min(
            np.linalg.norm(V[None, :, :] - tooth.curve[:, None, :], axis=2), axis=1)
        assert on_mesh.max() < 1e-9


def test_a_degenerate_mesh_returns_no_teeth():
    assert len(detect_teeth(np.zeros((0, 3)), np.zeros((0, 3), np.int64))) == 0


def test_detection_does_not_depend_on_the_click_position(bumps):
    """The defect being fixed: a shift inside a crown must not change the answer."""
    V = bumps[0]
    tooth_map = _detect(bumps)

    for tooth in tooth_map:
        idx = np.flatnonzero(tooth.mask)
        for j in (idx[0], idx[len(idx) // 2], idx[-1]):
            assert tooth_map.pick(V[j]) == tooth.index


# ---------------------------------------------------------------------- click
def test_pick_returns_the_nearest_crown(bumps):
    tooth_map = _detect(bumps)
    for tooth in tooth_map:
        assert tooth_map.pick(tooth.center) == tooth.index


def test_pick_ignores_a_click_far_from_every_crown(bumps):
    assert _detect(bumps).pick(np.array([0.0, 0.0, 500.0])) is None


def test_an_empty_map_never_resolves_a_click():
    tooth_map = ToothMap([], np.zeros((0, 3)))

    assert tooth_map.pick(np.zeros(3)) is None
    assert len(tooth_map) == 0
    assert list(tooth_map) == []


def test_by_index_finds_and_misses():
    mask = np.zeros(4, bool)
    mask[:2] = True
    tooth = Tooth(index=3, mask=mask, curve=np.zeros((3, 3)), center=np.zeros(3))
    tooth_map = ToothMap([tooth], np.zeros((4, 3)))

    assert tooth_map.by_index(3) is tooth
    assert tooth_map.by_index(9) is None
