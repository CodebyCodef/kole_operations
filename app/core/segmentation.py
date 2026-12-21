"""Tooth selection: grow a region from a click and trace its outline.

Real tooth segmentation is a research problem; this is the honest v1. The user
clicks a tooth, the region grows while the surface stays locally smooth and
within a radius, and the outline of that region becomes the margin curve. That
keeps one invariant that matters: **the curve is always the boundary of the
region that is protected**, so the carve engine can never cut into the tooth it
was told to preserve.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix

from .geometry import edge_graph, geodesic_distance, nearest_vertices, vertex_normals

__all__ = ["grow_region", "region_outline", "largest_loop"]


def grow_region(V: np.ndarray, F: np.ndarray, seed: np.ndarray | int, *,
                max_normal_deg: float = 40.0,
                max_radius_mm: float = 6.0) -> np.ndarray:
    """Return a boolean mask of the connected region around ``seed``.

    Growth stops on either of two limits, whichever comes first:

    * adjacent surface normals differ by more than ``max_normal_deg`` (a
      sharp ridge such as the transition from a tooth to the gingiva), or
    * the geodesic distance exceeds ``max_radius_mm`` (a safety net for flat
      scans where adjacent teeth may have similar normals).

    Local normal continuity lets growth follow a smoothly curved crown instead
    of stopping as soon as its normal differs from the clicked point.
    """
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int32)
    seed_idx = int(nearest_vertices(V, np.atleast_2d(seed))[0])

    normals = vertex_normals(V, F)
    cos_limit = np.cos(np.deg2rad(max_normal_deg))
    graph = edge_graph(V, F).tocoo()
    smooth_edges = np.einsum(
        "ij,ij->i", normals[graph.row], normals[graph.col]) > cos_limit
    graph = coo_matrix(
        (graph.data[smooth_edges],
         (graph.row[smooth_edges], graph.col[smooth_edges])),
        shape=graph.shape).tocsr()

    dist = geodesic_distance(V, F, [seed_idx], graph=graph)
    return np.isfinite(dist) & (dist <= max_radius_mm)


def region_outline(F: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    """Trace the boundary loops of a vertex mask as ordered vertex indices.

    An edge is on the boundary when exactly one incident face lies inside the
    mask. Loops are returned largest first; a region touching the scan border
    produces more than one loop.
    """
    F = np.asarray(F, np.int32)
    inside = mask[F].all(axis=1)
    faces = F[inside]
    if len(faces) == 0:
        return []

    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    key = np.sort(edges, axis=1)
    uniq, counts = np.unique(key, axis=0, return_counts=True)
    boundary = uniq[counts == 1]
    if len(boundary) == 0:
        return []

    # walk the boundary graph into loops
    neighbours: dict[int, list[int]] = defaultdict(list)
    for a, b in boundary:
        neighbours[int(a)].append(int(b))
        neighbours[int(b)].append(int(a))

    unused = set(map(tuple, boundary.tolist()))
    loops: list[np.ndarray] = []
    while unused:
        a, b = next(iter(unused))
        loop = [a, b]
        unused.discard((min(a, b), max(a, b)))
        prev, cur = a, b
        while True:
            nxt = None
            for cand in neighbours[cur]:
                edge = (min(cur, cand), max(cur, cand))
                if edge in unused:
                    nxt = cand
                    unused.discard(edge)
                    break
            if nxt is None:
                break
            loop.append(nxt)
            cur = nxt
            if nxt == loop[0]:
                break
        if len(loop) > 3:
            loops.append(np.asarray(loop[:-1] if loop[-1] == loop[0] else loop, np.int64))

    loops.sort(key=len, reverse=True)
    return loops


def largest_loop(loops: list[np.ndarray]) -> np.ndarray | None:
    return loops[0] if loops else None
