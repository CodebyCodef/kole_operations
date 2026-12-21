"""Local sulcus carve engine.

Replaces the shipped app's ``POST /api/oy_manuel``. The algorithm is a
displacement field, not a remesh:

1. Geodesic distance ``d`` from the margin curve is computed on the mesh
   surface (Euclidean distance would cut through the neighbour teeth).
2. A relief profile ``h(d)`` is zero at the margin, rises smoothly to its
   deepest point at ``ramp`` (0.25 mm) and fades to exactly zero at ``radius``
   (0.8 mm). This is the original product's shape: a narrow relief *at* the
   margin. The old 2 mm-out, 3.6 mm-wide profile left an untouched gum collar
   standing over a trench, which is the undercut users saw.
3. ``h`` is scaled by depth, zeroed on the tooth and on the margin curve, and
   smoothed as a scalar field.
4. Vertices move along ONE insertion axis -- the mean occlusal normal of the
   protected preparation -- not along their own normals. A height-field
   displacement along a fixed axis cannot create a new undercut with respect to
   that axis; a per-vertex normal on a concave wall points *under* the tooth
   and does.
5. A weighted Taubin pass (lambda 0.5, mu -0.53) relaxes the moved band without
   shrinking it. The tooth and the margin curve are frozen.
6. Any face that still inverts has its displacement halved, one ring at a time,
   until the mesh has no inverted faces. A printable mesh is not negotiable.

Golden rule (from the original product): tooth vertices never move. It is
enforced before and after every smoothing pass, so no pass can bleed a
millimetre of displacement onto the preparation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import (
    edge_graph,
    geodesic_distance,
    nearest_vertices,
    smooth_scalar_field,
    taubin_smooth,
    vertex_normals,
)

__all__ = ["SulcusParams", "PARAM_PRESETS", "carve_sulcus"]


@dataclass(frozen=True)
class SulcusParams:
    """Relief shape and smoothing. Distances are in millimetres."""

    radius: float = 0.8       # relief reaches exactly zero here
    sigma: float = 0.4        # Gaussian decay width of the outer slope
    ramp: float = 0.25        # smooth rise from the margin to the deepest point
    field_iterations: int = 5  # scalar-field smoothing
    taubin_iterations: int = 10  # position smoothing of the moved band
    lam: float = 0.5          # Taubin shrink step
    mu: float = -0.53         # Taubin expand step

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError("radius must be positive")
        if self.sigma <= 0.0:
            raise ValueError("sigma must be positive")
        if not 0.0 < self.ramp < self.radius:
            raise ValueError("ramp must be positive and smaller than radius")
        if self.field_iterations < 0 or self.taubin_iterations < 0:
            raise ValueError("smoothing iterations cannot be negative")


PARAM_PRESETS: dict[str, SulcusParams] = {
    # The original product's constants: NORMAL 0.8 / sigma 0.4,
    # THIN 0.4 / sigma 0.25. `ramp` is half the radius so the frozen tooth and
    # the moved gum meet without a cliff.
    "thin": SulcusParams(radius=0.4, sigma=0.25, ramp=0.12),
    "normal": SulcusParams(radius=0.8, sigma=0.4, ramp=0.25),
}


def _profile(d: np.ndarray, params: SulcusParams) -> np.ndarray:
    """Relief in [0, 1]: 0 at the margin, 1 at ``ramp``, 0 at ``radius``.

    The margin side is a smoothstep, so the frozen tooth and the moved gum meet
    without a step. The outer side is a Gaussian renormalised to hit exactly
    zero at ``radius``, so the relief cannot become a moat.
    """
    r, s, ramp = params.radius, params.sigma, params.ramp
    d = np.asarray(d, dtype=np.float64)
    h = np.zeros_like(d)

    inside = d < r
    u = np.clip(d / ramp, 0.0, 1.0)
    rise = u * u * (3.0 - 2.0 * u)
    span = r - ramp
    x = np.maximum(d - ramp, 0.0)
    tail = ((np.exp(-(x / s) ** 2) - np.exp(-(span / s) ** 2))
            / (1.0 - np.exp(-(span / s) ** 2)))
    h[inside] = (rise * np.clip(tail, 0.0, 1.0))[inside]
    return h


def _insertion_axis(normals: np.ndarray, tooth: np.ndarray,
                    seeds: np.ndarray) -> np.ndarray:
    """Unit occlusal direction of the protected preparation.

    The mean normal of a crown points occlusally. If the mask is nearly
    symmetric (mean length collapses), fall back to the margin normals, then to
    +z, so the engine always has a well-defined axis. This scan is not
    z-aligned: the axis is measured, never assumed.
    """
    axis = normals[tooth].mean(axis=0) if tooth.any() else np.zeros(3)
    if np.linalg.norm(axis) < 0.1:
        axis = normals[seeds].mean(axis=0)
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
        return np.array([0.0, 0.0, 1.0])
    return axis / length


def _clamp_inversions(V: np.ndarray, D: np.ndarray, F: np.ndarray,
                      graph, max_iterations: int = 24) -> np.ndarray:
    """Reduce displacement until no face has flipped.

    Halves the displacement of every vertex of an inverted face and damps the
    one-ring around it. Vertices that did not move (the tooth and the margin
    curve) stay frozen: a printable mesh must never be bought by moving the
    preparation. Returns the clamped displacement, same shape as ``D``.
    """
    V = np.asarray(V, np.float64)
    D = np.asarray(D, np.float64).copy()
    F = np.asarray(F, np.int64)
    scale = np.ones(len(V), np.float64)
    frozen = np.linalg.norm(D, axis=1) <= 1e-12

    tri = V[F]
    base = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])

    for _ in range(int(max_iterations)):
        moved = V + D * scale[:, None]
        tri2 = moved[F]
        n2 = np.cross(tri2[:, 1] - tri2[:, 0], tri2[:, 2] - tri2[:, 0])
        # ``<=`` catches an exactly degenerate face (zero area) too; a zero
        # normal is not a printable triangle any more than a reversed one.
        bad = np.einsum("ij,ij->i", base, n2) <= 0.0
        if not bad.any():
            break
        badv = np.zeros(len(V), bool)
        badv[F[bad].ravel()] = True
        ring = (graph.dot(badv.astype(np.float64)) > 0.0) & ~badv
        scale[badv] *= 0.5
        scale[ring] *= 0.75
        scale[frozen] = 1.0

    return D * scale[:, None]


def carve_sulcus(
    V: np.ndarray,
    F: np.ndarray,
    curve: np.ndarray,
    *,
    tooth: np.ndarray,
    depth_mm: float,
    mode: str = "normal",
    aprox: np.ndarray | None = None,
    aprox_reduction_mm: float = 0.2,
    extra_smooth: bool = False,
    params: SulcusParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Carve a sulcus around ``curve``.

    Parameters
    ----------
    V, F
        Input mesh. Not modified; a displaced copy is returned.
    curve
        Closed margin polyline, roughly on the surface. Points are snapped to
        the nearest vertices.
    tooth
        Boolean mask, True on the preparation. These vertices are frozen.
    depth_mm
        Requested relief depth at ``d == params.ramp``.
    mode
        ``"thin"`` or ``"normal"``; ignored when ``params`` is given.
    aprox
        Optional mask of vertices between neighbouring teeth; their
        displacement is reduced by ``aprox_reduction_mm``.
    extra_smooth
        Use the doubled smoothing count (the product's "Ekstra pürüzsüz").

    Returns
    -------
    (V_new, h)
        Displaced vertices and the signed displacement magnitude in mm, which
        the UI uses for the before/after colouring.
    """
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int32)
    if depth_mm <= 0:
        raise ValueError("depth_mm must be positive")
    if len(curve) < 3:
        raise ValueError("a margin curve needs at least 3 points")

    p = params or PARAM_PRESETS[mode]
    tooth = np.asarray(tooth, dtype=bool)
    graph = edge_graph(V, F)
    normals = vertex_normals(V, F)

    seeds = nearest_vertices(V, curve)
    axis = _insertion_axis(normals, tooth, seeds)
    d = geodesic_distance(V, F, seeds, graph=graph)
    d_raw = d

    iterations = p.field_iterations * (2 if extra_smooth else 1)
    for _ in range(iterations):
        # Smooth the distance field, not the profile. Smoothing the profile
        # itself destroys a 0.8 mm relief (measured: a 0.30 mm peak collapsed
        # to 0.11 mm); smoothing d only relaxes the noisy geodesic level sets.
        # Pin the margin every step so the curve cannot drift.
        d = smooth_scalar_field(d, graph, iterations=1, lam=0.45)
        d[seeds] = 0.0

    # Work on a unit-peak shape first, then scale, so smoothing cannot eat the
    # requested depth.
    shape = _profile(d, p)

    # Laplacian diffusion has infinite support: after smoothing, clamp the tail
    # so the groove cannot creep across the whole scan.
    shape[d_raw >= p.radius] = 0.0

    # Scale against the vertices that may actually move. The global peak can
    # sit on the frozen tooth; normalising against it would silently lose depth
    # on the gum.
    movable = ~tooth
    movable[seeds] = False
    peak = float(shape[movable].max()) if movable.any() else 0.0
    if peak > 1e-9:
        # Guard against amplifying noise when the curve covers very few vertices.
        shape *= min(1.0 / peak, 2.0)

    h = shape * float(depth_mm)
    h[tooth] = 0.0                      # smoothing may not touch the tooth
    h[seeds] = 0.0

    if aprox is not None and aprox_reduction_mm > 0:
        h[aprox] = np.maximum(0.0, h[aprox] - float(aprox_reduction_mm))

    np.clip(h, 0.0, float(depth_mm), out=h)

    V2 = V - axis[None, :] * h[:, None]

    # The spec's pipeline is `carve -> smooth (Taubin)`. The engine used to
    # smooth only the scalar field, which leaves the moved triangles as sharp
    # as the profile; the mesh itself must be relaxed.
    taubin_iterations = p.taubin_iterations * (2 if extra_smooth else 1)
    if taubin_iterations:
        # Smooth exactly the vertices that moved. The relief is already zero at
        # the outer edge and on the margin, so this boundary is geometrically
        # continuous; a spatial taper sharper than one edge would crease.
        weight = (h > 1e-12).astype(np.float64)
        weight[tooth] = 0.0
        V2 = taubin_smooth(V2, graph, weight=weight,
                           iterations=taubin_iterations, lam=p.lam, mu=p.mu)
        # Belt and braces: the golden rule is exact, not approximate.
        V2[tooth] = V[tooth]
        V2[seeds] = V[seeds]

    # Step 6 of the engine contract: no face may remain inverted. The clamp
    # works on the displacement actually produced by the carve + smoothing, and
    # re-freezes the tooth and the margin afterwards.
    D = V2 - V
    D[tooth] = 0.0
    D[seeds] = 0.0
    D = _clamp_inversions(V, D, F, graph)
    V2 = V + D
    V2[tooth] = V[tooth]
    V2[seeds] = V[seeds]

    return V2, h
