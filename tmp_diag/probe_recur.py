"""Probe: does a repeated flood (recur each piece above its own median height)
split a touching-crown region into single crowns?"""

import sys

sys.path[:0] = ["tests", "."]

import numpy as np
from scipy.sparse.csgraph import connected_components

from app.core.geometry import edge_graph, vertex_normals
from test_arch_stress import _arch, _missed

V, F, expected = _arch()
N = vertex_normals(V, F)
up = np.median(N, axis=0)
up /= np.linalg.norm(up)
lid = V @ up
A = edge_graph(V, F)
A.data[:] = 1.0
drop = N @ up
level = float(np.median(lid[drop < 0.7]))


def pieces(mask):
    sub = A.multiply(mask[:, None]).multiply(mask[None, :]).tocsr()
    _, lab = connected_components(sub, directed=False)
    labels = np.unique(lab[mask])
    return [mask & (lab == i) for i in labels]


def recur(mask, rounds=8):
    cur = [mask]
    for _ in range(rounds):
        nxt = []
        for m in cur:
            z = lid[m]
            w = float(np.percentile(z, 50))
            sub = m & (lid > w)
            ps = pieces(sub)
            if len(ps) >= 2:
                nxt.extend(ps)
            else:
                nxt.append(m)
        if len(nxt) == len(cur):
            break
        cur = nxt
    return cur


root = lid > level
tree = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(expected)
_, who = tree.query(V[:, :2])
for m in recur(root):
    centres = np.unique(who[m])
    print(f"piece: {m.sum():6d} verts z[{lid[m].min():.2f},{lid[m].max():.2f}] crowns in view {list(centres)}")
