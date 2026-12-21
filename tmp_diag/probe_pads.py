"""Probe: stage-by-stage on the four-pad fixture from tests/test_tooth_map.py."""

import sys

sys.path[:0] = ["tests", "."]

import numpy as np

import app.core.tooth_map as tm
from app.core.geometry import edge_graph, vertex_normals
from test_tooth_map import bumps as _bumps_fixture

V, F = _bumps_fixture.__wrapped__()

G = edge_graph(V, F)
A = tm._unit(G)
N = vertex_normals(V, F)
up = tm._occlusal_axis(N)
lid = tm._height_along(V, up)
drop = N @ up
level = tm._flood_level(lid, drop)
border = tm._border_vertices(V, up)
print("V", V.shape, "lid", np.round([lid.min(), lid.max()], 3), "level", round(level, 3))
print("drop pct", np.round(np.percentile(drop, [10, 50, 90]), 2))

raw = tm._components(A, lid > level)
print("pieces at level:", [(int(p.sum())) for p in raw])

ctx = tm._Context(V=V, F=F, graph=G, adjacency=A, lid=lid, normals=N, up=up,
                  rings=tm._rings(0.9, G), gap=1.2, lo_d=3.0, hi_d=15.0,
                  spacing=0.4, border=border, upper=True)
ctx.curvature = tm.mean_curvature(V, F, graph=G)
print("H pct", np.round(np.percentile(ctx.curvature, [5, 25, 50, 75, 95]), 2))
convex = tm._components(A, ctx.curvature <= 0.0)
print("convex pieces", len(convex), [int(p.sum()) for p in convex][:12])
seeds = tm._crown_tops(ctx, level)
print("seeds", len(seeds), [np.round(V[s], 2).tolist() for s in seeds][:6])
for s in seeds[:6]:
    region = tm._grow_crown(ctx, s)
    print(f"  seed {np.round(V[s],2)} -> region {region.sum():5d} verts, "
          f"radius {tm._size_radius(ctx, region):.2f} mm, x {V[region,0].mean():+.1f}")
teeth = tm._detect_from(ctx, level)
print("teeth:", len(teeth), [(t.index, int(t.mask.sum())) for t in teeth])
