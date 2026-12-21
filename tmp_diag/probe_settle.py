"""Settle it: what separates the four pads, on one page?

Measures, for a range of levels and thresholds on the ``bumps`` fixture:
pieces, their sizes, their pad owners, and their mean/median own-normal
direction -- a crown's own vertices face outward; a shared platform faces up.
"""

import sys

sys.path[:0] = ["tests", "."]

import numpy as np
from scipy.spatial import cKDTree

import app.core.tooth_map as tm
from app.core.geometry import edge_graph, vertex_normals
from test_tooth_map import bumps as bf

V, F = bf.__wrapped__()
A = tm._unit(edge_graph(V, F))
N = vertex_normals(V, F)
up = tm._occlusal_axis(N)
lid = tm._height_along(V, up)
drop = N @ up
tree = cKDTree(np.array([[-6.0, 0.0], [-2.0, 0.0], [2.0, 0.0], [6.0, 0.0]]))
_, who = tree.query(V[:, :2])

print("drop quantiles", np.round(np.quantile(drop, [0, .05, .2, .5, .8]), 3))
for w in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9):
    parts = tm._components(A, lid > w)
    desc = []
    for p in parts:
        own = float(np.median(drop[p]))
        desc.append((int(p.sum()), np.unique(who[p]).astype(int).tolist(), round(own, 2)))
    print(f"level {w:.2f}: {len(parts)} pieces {desc}")
