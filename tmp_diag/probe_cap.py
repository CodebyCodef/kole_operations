"""Probe: labels spaced more than the fixture's 6.6 mm do not separate by
height. If the crown cap is instead measured as a *centre* of every vertex's
cap area, the two cups of one crown label themselves."""

import sys

sys.path[:0] = ["tests", "."]

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from app.core.geometry import vertex_normals
from test_arch_stress import _arch

V, F, expected = _arch()
N = vertex_normals(V, F)
up = np.median(N, axis=0)
up /= np.linalg.norm(up)
lid = V @ up
keep = lid > 4.0
pts = V[keep]
inside = np.zeros(len(V), bool)
inside[np.flatnonzero(keep)] = True

cell = 0.5
origin = pts.min(0) - 2 * cell
dims = np.ceil((pts.max(0) - origin) / cell).astype(int) + 3
print("dims", dims)
occ = np.zeros(dims, np.int32)
idx = np.floor((pts - origin) / cell).astype(int)
np.add.at(occ, (idx[:, 0], idx[:, 1], idx[:, 2]), 1)
solid = ndimage.binary_fill_holes(occ > 0)
print("occ cells", (occ > 0).sum(), "solid", solid.sum())

# at z near the top of each column the cap is the crown top; for each radius
def cube(half):
    return np.ones((2 * half + 1,) * 3, bool)

def cap_segments(half):
    s = ndimage.binary_erosion(solid, cube(half), border_value=0)
    return s

tree = cKDTree(expected)
_, who = tree.query(pts[:, :2])
small = np.hypot(expected[:, 0].min(), 0)

with np.errstate(invalid="ignore"):
    for half in (2, 3, 4, 5, 6, 8, 10):
        s = cap_segments(half)
        nlab = ndimage.label(s)[1]
        # how many components fall mostly inside each crown (nearest centre within 3 mm)
        lab, n = ndimage.label(s)
        areas = np.bincount(lab.ravel())[1:]
        print(f"half={half} ({half*cell:.1f} mm): {n} pieces, sizes {np.sort(areas)[::-1][:12]}")

# a better test: for each vertex, the number of distinct crowns of stuff within its cap
def label_radii(half):
    return half * cell

# try: each crown ideal, what is the distance to the nearest other crown's solid at cap level?

# key question: does each crown form its own solid at the sulcus level (lid > 1.5)?
for lvl in (1.0, 1.5, 2.0, 2.5, 3.0):
    k = lid > lvl
    p = V[k]
    o = p.min(0) - 2 * cell
    d = np.ceil((p.max(0) - o) / cell).astype(int) + 3
    occ = np.zeros(d, np.int32)
    ii = np.floor((p - o) / cell).astype(int)
    np.add.at(occ, (ii[:, 0], ii[:, 1], ii[:, 2]), 1)
    sol = ndimage.binary_fill_holes(occ > 0)
    lab, n = ndimage.label(sol)
    areas = np.bincount(lab.ravel())[1:]
    keeparea = areas * cell ** 3
    print(f"lvl {lvl}: {n} solid pieces, >50mm3: {(keeparea > 50).sum()}, sizes {np.sort(keeparea)[::-1][:14].round(0)}")
