"""Mesh geometry primitives used by the carve engine.

Everything here operates on plain NumPy arrays so it can run in a worker thread
without touching Qt, VTK or any GPU state.

Conventions
-----------
V : (n, 3) float64  vertex positions, millimetres
F : (m, 3) int32    triangle indices, counter-clockwise when seen from outside
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

__all__ = [
    "vertex_normals",
    "edge_graph",
    "geodesic_distance",
    "smooth_scalar_field",
    "taubin_smooth",
    "nearest_vertices",
]


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals.

    Uses ``bincount`` instead of ``np.add.at``: the latter is a Python-level
    loop over faces and dominates runtime on scan-sized meshes (~500k faces).
    """
    tri = V[F]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = len(V)
    flat = F.ravel()
    vn = np.empty((n, 3), dtype=np.float64)
    for axis in range(3):
        vn[:, axis] = np.bincount(flat, weights=np.repeat(face_n[:, axis], 3), minlength=n)
    length = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(length, 1e-12)


def edge_graph(V: np.ndarray, F: np.ndarray) -> csr_matrix:
    """Symmetric sparse adjacency matrix with edge lengths as weights."""
    e = np.vstack((F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]))
    n = len(V)
    # Deduplicate undirected edges through one 1-D key. Row-wise ``np.unique``
    # is about twice as slow, and this runs on every tooth selection.
    lo = np.minimum(e[:, 0], e[:, 1]).astype(np.int64)
    hi = np.maximum(e[:, 0], e[:, 1]).astype(np.int64)
    key = np.unique(lo * n + hi)
    lo, hi = key // n, key % n
    w = np.linalg.norm(V[lo] - V[hi], axis=1)
    rows = np.concatenate((lo, hi))
    cols = np.concatenate((hi, lo))
    data = np.concatenate((w, w))
    return coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()


def nearest_vertices(V: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Snap arbitrary 3-D points onto the closest vertices.

    Returns unique indices so callers can use them as Dijkstra seeds.
    """
    _, idx = cKDTree(V).query(np.atleast_2d(points))
    return np.unique(np.asarray(idx).ravel())


def geodesic_distance(V: np.ndarray, F: np.ndarray, seeds: np.ndarray,
                      graph: csr_matrix | None = None) -> np.ndarray:
    """Shortest path length (mm) from the seed vertices to every vertex.

    A virtual source node is connected to every seed with a zero-weight edge,
    so a single Dijkstra run suffices. Running ``dijkstra`` once per seed and
    taking ``min(axis=0)`` needs ``len(seeds) x n`` doubles, which for a margin
    curve of a few thousand vertices and a 500k-vertex scan is tens of
    gigabytes -- the reason this implementation is shaped the way it is.
    """
    seeds = np.unique(np.asarray(seeds, dtype=np.int64))
    if seeds.size == 0:
        raise ValueError("geodesic_distance needs at least one seed vertex")

    g = edge_graph(V, F) if graph is None else graph
    n = len(V)
    gc = g.tocoo()
    source = n
    rows = np.concatenate((gc.row, np.full(seeds.size, source), seeds))
    cols = np.concatenate((gc.col, seeds, np.full(seeds.size, source)))
    data = np.concatenate((gc.data, np.zeros(2 * seeds.size)))
    augmented = coo_matrix((data, (rows, cols)), shape=(n + 1, n + 1)).tocsr()

    dist = dijkstra(augmented, directed=False, indices=source)
    return dist[:n]


def smooth_scalar_field(h: np.ndarray, graph: csr_matrix, iterations: int = 5,
                        lam: float = 0.45) -> np.ndarray:
    """Laplacian smoothing of a per-vertex scalar field.

    ``h <- (1 - lam) * h + lam * mean(h over neighbours)``

    Isolated vertices (degree 0) keep their value instead of dividing by zero.
    """
    h = np.asarray(h, dtype=np.float64)
    degree = np.asarray(graph.sum(axis=1)).ravel()
    isolated = degree <= 0
    inv_degree = np.where(isolated, 0.0, 1.0 / np.maximum(degree, 1e-12))
    for _ in range(iterations):
        neighbour_mean = (graph @ h) * inv_degree
        neighbour_mean[isolated] = h[isolated]
        h = (1.0 - lam) * h + lam * neighbour_mean
    return h


def taubin_smooth(V: np.ndarray, graph: csr_matrix,
                  weight: np.ndarray | None = None, iterations: int = 10,
                  lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Taubin (lambda/mu) position smoothing with per-vertex weights.

    Alternates a shrinking Laplacian step with an expanding one, so it removes
    high-frequency noise without shrinking the surface. A plain Laplacian would
    eat the carve depth. ``weight == 0`` freezes a vertex; ``1`` smooths it
    fully.

    Uses uniform adjacency (each neighbour counts once), which is the standard
    Taubin operator and is insensitive to the scan's uneven edge lengths.
    """
    V = np.asarray(V, dtype=np.float64).copy()
    iterations = int(iterations)
    if iterations <= 0:
        return V

    w = (np.ones(len(V)) if weight is None
         else np.clip(np.asarray(weight, dtype=np.float64), 0.0, 1.0))
    adj = graph.copy()
    adj.data[:] = 1.0
    degree = np.asarray(adj.sum(axis=1)).ravel()
    isolated = degree <= 0
    inv_degree = np.where(isolated, 0.0, 1.0 / np.maximum(degree, 1e-12))
    wc = w[:, None]

    for _ in range(iterations):
        for factor in (lam, mu):
            neighbour_mean = (adj @ V) * inv_degree[:, None]
            neighbour_mean[isolated] = V[isolated]
            V += wc * factor * (neighbour_mean - V)
    return V
