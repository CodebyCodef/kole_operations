"""Probe: mixed displacement -- height along the occlusal axis *and* along the
ring's own height (copying the margin), which is what a dentist sees.

On a gum ring with a real sulcus, a relief that only moves along the axis is
geometrically pinned at fixed heights (measured: the groove floor rises and
falls with z), so the groove is shallower than asked and leaves moats. Adding
the component that follows the ring's own height should flatten the floor.
"""

import sys

sys.path[:0] = ["."]

import numpy as np

from app.core.carve import SulcusParams
from app.core.geometry import (
    edge_graph,
    geodesic_distance,
    nearest_vertices,
    smooth_scalar_field,
    vertex_normals,
)


def gum_ring(radius=10.0, groove=(0.9, 0.45), subdivisions=6):
    import trimesh
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    if groove is not None:
        width, depth = groove
        r = np.linalg.norm(V, axis=1)
        pull = depth * np.exp(-(V[:, 2] / width) ** 2)
        V = V * ((r - pull) / r)[:, None]
    return V, F


def ring_curve(samples=240, radius=10.0):
    t = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    return np.column_stack((radius * np.cos(t), radius * np.sin(t), np.zeros(samples)))


def profile(d, p: SulcusParams):
    r, s, ramp = p.radius, p.sigma, p.ramp
    u = np.clip(d / ramp, 0.0, 1.0)
    rise = u * u * (3 - 2 * u)
    x = np.maximum(d - ramp, 0.0)
    span = r - ramp
    tail = ((np.exp(-(x / s) ** 2) - np.exp(-(span / s) ** 2))
            / (1 - np.exp(-(span / s) ** 2)))
    return np.where(d < r, rise * np.clip(tail, 0, 1), 0.0)


def ring_height_at(V, curve, axis, e1, e2):
    """The curve's own height along the axis, sampled by angle around it."""
    C = curve - np.outer(curve @ axis, axis)
    cang = np.arctan2(C @ e2, C @ e1)
    o = np.argsort(cang)
    cang, ch = cang[o], (curve @ axis)[o]
    base = V - np.outer(V @ axis, axis)
    ang = np.arctan2(base @ e2, base @ e1)
    ang = np.where(ang < cang[0], ang + 2 * np.pi, ang)
    return np.interp(ang, np.r_[cang, cang[0] + 2 * np.pi],
                     np.r_[ch, ch[0]])


def carve(V, F, curve, tooth, *, depth_mm=0.3, params=None, follow=0.0, iters=5):
    p = params or SulcusParams()
    G = edge_graph(V, F)
    N = vertex_normals(V, F)
    axis = N[tooth].mean(0)
    axis /= np.linalg.norm(axis)
    seeds = nearest_vertices(V, curve)
    d = geodesic_distance(V, F, seeds, graph=G)
    for _ in range(iters):
        d = smooth_scalar_field(d, G, iterations=1, lam=0.45)
        d[seeds] = 0.0
    w = profile(d, p)
    peak = w[~tooth].max()
    if peak > 1e-9:
        w *= min(1.0 / peak, 2.0)
    h = w * depth_mm
    h[tooth] = 0.0
    h[seeds] = 0.0

    e1 = np.cross(axis, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    lift = follow * ring_height_at(V, curve, axis, e1, e2)
    # every moved vertex of one ring takes the SAME new height along the axis
    D = -(hit := axis[None, :] * (h[:, None] + lift[:, None] * (h > 1e-12)[:, None]))
    V2 = V + D
    return V2, h, hit


def report(name, V, F, curve, tooth, **kw):
    seeds = nearest_vertices(V, curve)
    V2, h, D = carve(V, F, curve, tooth, **kw)
    tri, tri2 = V[F], V2[F]
    n1 = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n2 = np.cross(tri2[:, 1] - tri2[:, 0], tri2[:, 2] - tri2[:, 0])
    inverted = int((np.einsum("ij,ij->i", n1, n2) <= 0).sum())
    r0, r2 = np.linalg.norm(V, axis=1), np.linalg.norm(V2, axis=1)
    deeper = r2 - r0
    ang = np.arctan2(V[:, 1], V[:, 0])
    band = ~tooth & (np.abs(V[:, 2]) < 0.45) & (h > 1e-9)
    bins = ((ang[band] + np.pi) / (2 * np.pi) * 48).astype(int) % 48
    idx = np.flatnonzero(band)
    fl = np.array([-deeper[idx[bins == b]].min() if (bins == b).any() else np.nan
                   for b in range(48)])
    fl = fl[~np.isnan(fl)]
    # floor flatness: stdev of per-sector floor vs its mean
    print(f"{name:26s} floor mean {fl.mean():.3f} (asked {kw.get('depth_mm', 0.3)}) "
          f"min {fl.min():.3f} max {fl.max():.3f} sd {fl.std():.3f}  "
          f"inverted {inverted}  seed-move {np.abs(V2[seeds] - V[seeds]).max():.1e}")
    return fl


V, F = gum_ring()
curve, tooth = ring_curve(), None
tooth = V[:, 2] > 0.6
print("verts", len(V))
for follow in (0.0, 0.5, 1.0):
    report(f"follow={follow:.1f} normal", V, F, curve, tooth, follow=follow)
for follow in (0.0, 1.0):
    report(f"follow={follow:.1f} thin  ", V, F, curve, tooth, follow=follow,
           params=SulcusParams(radius=0.4, sigma=0.25, ramp=0.12))
