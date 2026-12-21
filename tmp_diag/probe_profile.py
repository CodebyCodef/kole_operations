"""Probe: height profile of the arch fixture, and where splits appear."""

import sys

sys.path[:0] = ["tests", "."]

import numpy as np
from scipy.sparse.csgraph import connected_components

from app.core.geometry import edge_graph, vertex_normals
from test_arch_stress import _arch

np.set_printoptions(linewidth=200, suppress=True)

V, F, expected = _arch()
N = vertex_normals(V, F)
up = np.median(N, axis=0)
up /= np.linalg.norm(up)
lid = V @ up
A = edge_graph(V, F)
A.data[:] = 1.0

print("expected crown centres:")
print(np.round(expected, 2))

# height along the arch: bin by nearest expected crown centre
from scipy.spatial import cKDTree

tree = cKDTree(expected)
_, who = tree.query(V[:, :2])
for i in range(len(expected)):
    sel = who == i
    print(f"crown {i:2d} verts {sel.sum():6d} z[{lid[sel].min():.2f},{np.percentile(lid[sel],50):.2f},{lid[sel].max():.2f}]")

# lowest ridge along the line between consecutive crown centres
for i in range(len(expected) - 1):
    a, b = expected[i], expected[i + 1]
    t = np.linspace(0, 1, 40)
    pts = a[None, :] * (1 - t[:, None]) + b[None, :] * t[:, None]
    d, j = cKDTree(V[:, :2]).query(pts)
    print(f"ridge {i}-{i+1}: min z {lid[j].min():.2f} at t={t[np.argmin(lid[j])]:.2f} (gap {np.linalg.norm(b-a):.1f} mm)")

for lvl in (3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0):
    keep = lid > lvl
    _, lab = connected_components(A.multiply(keep[:, None]).multiply(keep[None, :]).tocsr(), directed=False)
    sizes = np.bincount(lab[keep])
    big = np.sort(sizes[sizes > 100])[::-1]
    print(f"lvl {lvl:4.1f}: {len(big):3d} pieces {big[:20]}")
