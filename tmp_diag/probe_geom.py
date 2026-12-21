"""Geometry of the two fixtures, in one page: height field, edges, valleys.

Answers, for both ``bumps`` (tests/test_tooth_map.py) and ``_arch``
(tests/test_arch_stress.py):

* the height profile between crowns,
* whether a sulcus exists at the crown boundary (concave + below surroundings),
* how narrow the necks between crowns are.
"""

import sys

sys.path[:0] = ["tests", "."]

import numpy as np

from app.core.geometry import vertex_normals
from test_arch_stress import _arch
from test_tooth_map import bumps as _bumps


def describe(name, V, F, centres, t):
    """Print the crown-boundary profile along every line between neighbours."""
    tree = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(centres)
    _, who = tree.query(V[:, :2])
    up = np.array([0.0, 0.0, 1.0])
    lid = V @ up
    print(f"\n== {name}: {len(V)} verts, {len(centres)} crowns, edge "
          f"{np.median(np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)):.3f} mm")
    order = np.argsort(centres[:, 0])
    for a, b in zip(order[:-1], order[1:]):
        p, q = centres[a], centres[b]
        ts = np.linspace(0, 1, 25)
        pts = p[None] * (1 - ts[:, None]) + q[None] * ts[:, None]
        d, j = tree_pts(V).query(pts)
        z = lid[j]
        print(f"  {a}->{b}: gap {np.linalg.norm(q - p):.1f} mm  neck min z "
              f"{z.min():.2f} at t={ts[np.argmin(z)]:.2f}  crown z "
              f"{np.median(lid[who == a]):.2f}")
    return lid, who


def tree_pts(V):
    from scipy.spatial import cKDTree
    return cKDTree(V[:, :2])


V, F, expected = _arch()
describe("arch", V, F, expected, None)
V, F = _bumps.__wrapped__()
describe("pads", V, F, np.array([[-6.0, 0.0], [-2.0, 0.0], [2.0, 0.0], [6.0, 0.0]]), None)
