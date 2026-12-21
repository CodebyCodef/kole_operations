"""Probe: carve by copying the margin's own height profile around the ring.

Idea (product descripton): the margin ring is the mould. One tooth's groove
follows the ring's curvature. Here the displacement is built in the frame
(tangent, outward-in-surface, occlusal axis) of the curve:

* along the ring: the ring's own height (so the floor follows the curvature),
* outwards: a V groove, floor at ``ramp``, back to zero at ``radius``.

Compares, on a gum ring: radial depth (what a dentist sees) vs the carved
height reported, spread of the floor around the ring, and inversion count.
"""

import sys

sys.path[:0] = ["."]

import numpy as np
from scipy.sparse import csr_matrix

from app.core.carve import SulcusParams, _clamp_inversions
from app.core.geometry import (
    edge_graph,
    geodesic_distance,
    nearest_vertices,
    smooth_scalar_field,
    vertex_normals,
)
from app.core.margin import resample_closed  # noqa: F401  (API parity)


def gum_ring(radius=10.0, groove=None, subdivisions=5):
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


def ring_curve(samples=160, radius=10.0):
    t = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    return np.column_stack((radius * np.cos(t), radius * np.sin(t), np.zeros(samples)))


def ring_profile(rho, params: SulcusParams):
    """V groove: 0 at the ring, 1 at ``ramp``, 0 at ``radius``."""
    r, s, ramp = params.radius, params.sigma, params.ramp
    rho = np.asarray(rho, np.float64)
    inner = 1.0 - (1.0 - np.clip(rho / ramp, 0, 1)) ** 2
    x = np.maximum(rho - ramp, 0.0)
    span = r - ramp
    tail = ((np.exp(-(x / s) ** 2) - np.exp(-(span / s) ** 2))
            / (1.0 - np.exp(-(span / s) ** 2)))
    return np.where(rho < r, inner * np.clip(tail, 0, 1), 0.0)


def carve(model, V, F, curve, tooth, depth_mm=0.3, params=None, iters=5):
    p = params or SulcusParams()
    G = edge_graph(V, F)
    N = vertex_normals(V, F)
    axis = N[tooth].mean(0)
    axis /= np.linalg.norm(axis)
    seeds = nearest_vertices(V, curve)
    smooth = smooth_scalar_field

    if model == "axis_profile":
        d = geodesic_distance(V, F, seeds, graph=G)
        for _ in range(iters):
            d = smooth(d, G, iterations=1, lam=0.45)
            d[seeds] = 0.0
        h = d  # placeholder, filled below
        raise SystemExit
    # --- ring-copied profile -------------------------------------------------
    # signed outward distance in the plane perpendicular to the axis
    e1 = np.cross(axis, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    base = V - np.outer(V @ axis, axis)
    C = curve - np.outer(curve @ axis, axis)
    base /= np.maximum(np.linalg.norm(base, axis=1), 1e-12)[:, None]
    C = C / np.maximum(np.linalg.norm(C, axis=1), 1e-12)[:, None]
    base *= 10.0
    C *= 10.0
    ang = np.arctan2(base @ e2, base @ e1)
    cang = np.arctan2(C @ e2, C @ e1)
    order = np.argsort(cang)
    cang_s, C_s = cang[order], C[order]
    # radial (outward from the ring's centre) distance to the ring at this angle
    crad = np.linalg.norm(C_s, axis=1)
    brad = np.linalg.norm(base, axis=1)
    rad_at_ang = np.interp(ang, np.r_[cang_s, cang_s[0] + 2 * np.pi],
                            np.r_[crad, crad[0]])
    cht_at_ang = np.interp(ang, np.r_[cang_s, cang_s[0] + 2 * np.pi],
                            np.r_[C_s @ axis, (C_s @ axis)[0]])
    rho = brad - rad_at_ang
    h = ring_profile(rho, p)
    # follow the ring's own height: shift the vertex toward the ring height
    to_ring = cht_at_ang - (V @ axis)
    # 5-band smoothing of h itself, pinned at the seeds
    w = h.copy()
    for _ in range(iters):
        w = smooth(w, G, iterations=1, lam=0.45)
        w[seeds] = 0.0
    peak = w[~tooth].max()
    if peak > 1e-9:
        w *= min(1.0 / peak, 2.0)
    hh = w * depth_mm
    hh[tooth] = 0.0
    hh[seeds] = 0.0
    D = -(axis[None, :] * hh[:, None]) - to_ring[:, None] * axis[None, :] * (hh > 0)[:, None] * 0.0
    V2 = V + D
    return V2, hh


def report(name, V, F, curve, tooth, **kw):
    from app.core.geometry import nearest_vertices as nv
    seeds = nv(V, curve)
    V2, h = carve(name, V, F, curve, tooth, **kw)
    tri, tri2 = V[F], V2[F]
    n1 = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n2 = np.cross(tri2[:, 1] - tri2[:, 0], tri2[:, 2] - tri2[:, 0])
    inverted = int((np.einsum("ij,ij->i", n1, n2) <= 0).sum())
    r0 = np.linalg.norm(V, axis=1)
    r2 = np.linalg.norm(V2, axis=1)
    deeper = r2 - r0            # negative = pulled inward = deeper groove
    moved = np.linalg.norm(V2 - V, axis=1) > 1e-9
    ang = np.arctan2(V[:, 1], V[:, 0])
    band = ~tooth & (np.abs(V[:, 2]) < 0.4)
    bins = ((ang[band] + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    idx = np.flatnonzero(band)
    floor = np.array([deeper[idx[bins == b]].min() if (bins == b).any() else np.nan
                      for b in range(36)])
    valid = -floor[~np.isnan(floor)]
    print(f"{name}: max radial depth {valid.max():.3f} (asked {kw.get('depth_mm', 0.3)}) "
          f"min {valid.min():.3f} median {np.median(valid):.3f} spread {valid.max()-valid.min():.3f}")
    print(f"   inverted {inverted}  moved {moved.sum()}  seed moved {np.abs(V2[seeds]-V[seeds]).max():.2e}")
    return h


V, F = gum_ring(groove=(0.9, 0.45))
curve = ring_curve()
tooth = V[:, 2] > 0.6
report("ring-copy normal", V, F, curve, tooth)
report("ring-copy thin  ", V, F, curve, tooth, params=SulcusParams(radius=0.4, sigma=0.25, ramp=0.12))
V0, F0 = gum_ring(groove=None)
report("ring-copy no groove", V0, F0, curve, tooth)
