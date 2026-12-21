"""Tooth selection.

The design keeps one invariant worth testing: the outline of the protected
region *is* the margin curve. If those two ever disagree, the carve engine can
cut into the tooth it was told to protect.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from app.core.segmentation import grow_region, largest_loop, region_outline


@pytest.fixture(scope="module")
def sphere():
    m = trimesh.creation.icosphere(subdivisions=4, radius=10.0)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int32)


def test_region_grows_around_the_seed(sphere):
    V, F = sphere
    seed = V[int(np.argmax(V[:, 2]))]          # north pole
    mask = grow_region(V, F, seed)

    assert mask.sum() > 20
    assert mask[V[:, 2] > 9.0].all(), "the cap around the click must be included"
    assert not mask[V[:, 2] < 0.0].any(), "the opposite hemisphere must not be"


def test_region_is_connected(sphere):
    V, F = sphere
    seed = V[int(np.argmax(V[:, 2]))]
    mask = grow_region(V, F, seed)

    # every selected vertex must be reachable from the seed inside the mask
    from collections import deque

    adjacency = {}
    for a, b, c in F:
        adjacency.setdefault(int(a), set()).update((int(b), int(c)))
        adjacency.setdefault(int(b), set()).update((int(a), int(c)))
        adjacency.setdefault(int(c), set()).update((int(a), int(b)))

    start = int(np.flatnonzero(mask)[0])
    seen = {start}
    queue = deque([start])
    while queue:
        v = queue.popleft()
        for w in adjacency[v]:
            if mask[w] and w not in seen:
                seen.add(w)
                queue.append(w)

    assert seen == set(np.flatnonzero(mask).tolist())


def test_growth_follows_smooth_curvature_beyond_the_seed_normal_limit(sphere):
    V, F = sphere
    seed_idx = int(np.argmax(V[:, 2]))
    mask = grow_region(V, F, V[seed_idx], max_radius_mm=8.0)
    normals = trimesh.Trimesh(vertices=V, faces=F, process=False).vertex_normals
    seed_alignment = normals[mask] @ normals[seed_idx]

    assert np.any(seed_alignment < np.cos(np.deg2rad(40.0)))


def test_outline_is_consistent_with_the_region(sphere):
    """Every returned edge must have exactly one incident face inside the mask."""
    V, F = sphere
    seed = V[int(np.argmax(V[:, 2]))]
    mask = grow_region(V, F, seed)
    loop = largest_loop(region_outline(F, mask))

    assert loop is not None and len(loop) >= 8

    inside = mask[F].all(axis=1)
    edge_inside = {}
    for tri, is_in in zip(F, inside):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (min(int(a), int(b)), max(int(a), int(b)))
            edge_inside[key] = edge_inside.get(key, 0) + int(is_in)

    for i, a in enumerate(loop):
        b = loop[(i + 1) % len(loop)]
        key = (min(int(a), int(b)), max(int(a), int(b)))
        assert key in edge_inside, "outline edge must belong to the mesh"
        assert edge_inside[key] == 1, "outline edge must be on the region border"


def test_empty_mask_has_no_outline(sphere):
    V, F = sphere
    assert region_outline(F, np.zeros(len(V), bool)) == []


def test_largest_loop_of_nothing_is_none():
    assert largest_loop([]) is None


def test_small_radius_yields_a_small_region(sphere):
    V, F = sphere
    seed = V[int(np.argmax(V[:, 2]))]
    wide = grow_region(V, F, seed, max_radius_mm=18.0)
    tight = grow_region(V, F, seed, max_radius_mm=3.0)
    assert tight.sum() < wide.sum()


def test_default_radius_stops_growth_before_a_neighbour_on_a_flat_scan():
    """Similar normals on a flat scan must not let one pick span several teeth."""
    xs = np.linspace(-12.0, 12.0, 49)
    ys = np.linspace(-4.0, 4.0, 17)
    xx, yy = np.meshgrid(xs, ys)
    V = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))

    faces = []
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            a = j * len(xs) + i
            b = a + 1
            c = a + len(xs)
            faces.extend(((a, b, c + 1), (a, c + 1, c)))
    F = np.asarray(faces, dtype=np.int32)

    mask = grow_region(V, F, np.array([0.0, 0.0, 0.0]))
    near_idx = np.argmin(np.sum((V - [5.0, 0.0, 0.0]) ** 2, axis=1))
    neighbour_idx = np.argmin(np.sum((V - [7.0, 0.0, 0.0]) ** 2, axis=1))

    assert mask[near_idx]
    assert not mask[neighbour_idx]
