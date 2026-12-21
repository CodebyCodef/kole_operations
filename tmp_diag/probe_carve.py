"""Probe: carve quality on a realistic gum ring (sphere + sulcus groove).

The sphere fixture has no sulcus, so the carve there is not representative.
This checks the properties a dentist would judge:

* the groove floor is actually ``depth`` deep at its deepest point,
* the groove is smooth in height along the margin (no scalloping / spiky ring),
* the gum just outside the margin is lowered (no untouched collar),
* the tooth and the margin ring did not move,
* no face is inverted, no new undercut w.r.t. the insertion axis.
"""

import sys

sys.path[:0] = ["."]

import numpy as np
import trimesh

from app.core.carve import PARAM_PRESETS, SulcusParams, carve_sulcus
from app.core.geometry import nearest_vertices, vertex_normals


def gum_ring(radius=10.0, groove=None, subdivisions=5):
    """Sphere with a circumferential sulcus at the equator.

    ``groove`` = (width_mm, depth_mm) pulls the surface inward around z=0 in a
    smooth V, like the gingival sulcus around a crown.
    """
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    if groove is not None:
        width, depth = groove
        r = np.linalg.norm(V, axis=1)
        z = V[:, 2]
        # smooth trough: depth * exp(-(z/width)^2), pulled radially inward
        pull = depth * np.exp(-(z / width) ** 2)
        scale = (r - pull) / r
        V = V * scale[:, None]
    return V, F


def ring_curve(z0=0.0, radius=10.0, samples=160):
    t = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    return np.column_stack((radius * np.cos(t), radius * np.sin(t), np.full_like(t, z0)))


def inspect(name, V, F, curve, D=0.3, params=None, mode="normal"):
    r = np.linalg.norm(V, axis=1)
    tooth = V[:, 2] > 0.6           # the crown, above the groove
    V2, h = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=D, mode=mode, params=params)

    seeds = nearest_vertices(V, curve)
    moved = np.linalg.norm(V2 - V, axis=1)
    tri, tri2 = V[F], V2[F]
    n1 = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n2 = np.cross(tri2[:, 1] - tri2[:, 0], tri2[:, 2] - tri2[:, 0])
    inverted = int((np.einsum("ij,ij->i", n1, n2) <= 0).sum())

    axis = vertex_normals(V, F)[tooth].mean(axis=0)
    axis /= np.linalg.norm(axis)
    N0, N2v = vertex_normals(V, F), vertex_normals(V2, F)
    hidden = int(((moved > 1e-9) & (N0 @ axis > 0.15) & (N2v @ axis < -0.05)).sum())

    # scalloping: height of the groove floor as a function of the angle around
    ang = np.arctan2(V[:, 1], V[:, 0])
    band = ~tooth & (V[:, 2] < 0.35) & (V[:, 2] > -0.35)
    bins = ((ang[band] + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    floor = np.zeros(36)
    idx = np.flatnonzero(band)
    for b in range(36):
        sel = idx[bins == b]
        floor[b] = h[sel].max() if len(sel) else np.nan
    valid = floor[~np.isnan(floor)]
    print(f"{name}: depth max {h.max():.3f} (asked {D}) "
          f"floor per 10deg: min {valid.min():.3f} median {np.median(valid):.3f} "
          f"spread {valid.max()-valid.min():.3f}")
    print(f"   inverted {inverted}  undercut {hidden}  "
          f"tooth moved {moved[tooth].max():.2e}  margin moved {moved[seeds].max():.2e}  "
          f"ring h@{np.abs(V[:,2])<0.2}: {h[np.abs(V[:,2])<0.2].mean():.3f}")
    return h


V, F = gum_ring(groove=(0.9, 0.45))
curve = ring_curve()
print("gum ring: verts", len(V))
inspect("normal+groove", V, F, curve)
inspect("thin+groove  ", V, F, curve, mode="thin")
inspect("extra smooth ", V, F, curve, params=SulcusParams(radius=0.8, sigma=0.4, ramp=0.25,
                                                          field_iterations=10, taubin_iterations=20))

for name, p in (("rim normal", SulcusParams(radius=0.8, sigma=0.26, ramp=0.45,
                                           field_iterations=5, taubin_iterations=10)),
                ("rim normal7", SulcusParams(radius=0.8, sigma=0.26, ramp=0.45,
                                             field_iterations=7, taubin_iterations=10)),
                ("rim thin  ", SulcusParams(radius=0.4, sigma=0.14, ramp=0.30,
                                            field_iterations=5, taubin_iterations=10))):
    inspect(name, V, F, curve, params=p)

# how wide is one edge here?
e = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)
print("median edge %.3f mm" % np.median(e))

V0, F0 = gum_ring(groove=None)
inspect("no sulcus    ", V0, F0, curve)

# Candidate: a pure Gaussian tail from the margin (no inner smoothstep), which
# reaches depth exactly at the margin and decays over sigma -- the same support
# as the current Normal profile, but monotone, so no thin sliver floor.
import app.core.carve as carve_mod


def gauss_profile(d, radius, sigma):
    d = np.asarray(d, np.float64)
    span = radius
    tail = (np.exp(-(np.minimum(d, span) / sigma) ** 2) - np.exp(-(span / sigma) ** 2)) \
        / (1.0 - np.exp(-(span / sigma) ** 2))
    h = np.where(d < span, tail, 0.0)
    return np.clip(h, 0.0, 1.0)


for name, p in (("gauss normal", SulcusParams(radius=0.8, sigma=0.4, ramp=0.25,
                                              field_iterations=5, taubin_iterations=10)),
                ("gauss thin  ", SulcusParams(radius=0.4, sigma=0.25, ramp=0.12,
                                              field_iterations=5, taubin_iterations=10))):
    original = carve_mod._profile
    carve_mod._profile = lambda d, params, p=p: gauss_profile(d, p.radius, p.sigma)
    try:
        inspect(name, V, F, curve, params=p)
    finally:
        carve_mod._profile = original
