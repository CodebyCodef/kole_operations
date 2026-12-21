"""Probe: what does a height field + flood actually give on the arch fixture?

Goal: confirm (a) the occlusal axis and the flood level separate crowns from
gingiva, (b) crowns touch through the contact ridge, (c) how a raised flood
level splits them.
"""

import sys

sys.path[:0] = ["tests", "."]

import numpy as np
from scipy.sparse.csgraph import connected_components

from app.core.geometry import edge_graph, vertex_normals
from test_arch_stress import _arch

V, F, expected = _arch()
print("V", V.shape, "F", F.shape, "crowns", expected.shape[0])

N = vertex_normals(V, F)
up = np.median(N, axis=0)
up /= np.linalg.norm(up)
print("occlusal axis", np.round(up, 3))
lid = V @ up
drop = N @ up
print("drop percentiles", np.round(np.percentile(drop, [5, 25, 50, 75, 95]), 2))

nonfacing = drop < 0.7
level = float(np.median(lid[nonfacing]))
print("flood level", round(level, 2), "lid range", round(lid.min(), 2), round(lid.max(), 2))

A = edge_graph(V, F)
A.data[:] = 1.0

for extra in (0.0, 0.5, 1.0, 1.5, 2.0):
    lvl = level + extra
    _, lab = connected_components(A.multiply((lid > lvl)[:, None]).multiply((lid > lvl)[None, :]).tocsr(), directed=False)
    keep = lid > lvl
    sizes = np.bincount(lab[keep])
    big = np.sort(sizes[sizes > 200])[::-1]
    # how many kept pieces overlap each expected crown (nearest vertex)
    print(f"level +{extra:3.1f}: kept {keep.sum():6d} verts, sizes>200 {len(big):3d} -> {big[:16]}")
