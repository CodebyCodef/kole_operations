"""Automatic tooth map: one closed crown region per tooth.

Why this shape
--------------
A crown is the one thing an intra-oral scan makes unambiguous: a **cap raised
above the gingiva and closed in by a sulcus**. The sulcus is what a dentist
reads as the tooth boundary, and every real scan shows it.

The detector reads it as **water**. A height field is flooded from below and a
crown is a hill above the water: once the crowns are dry, the gingiva between
them separates them. The water level comes from the *direction* of the vertex
normals, not from a global percentile of curvature -- a percentile coarsens it
so the incisors (a few hundred facets each) and the arch-end molars share one
bucket, and on a curved arch a level plane is not level. The arch's own
occlusal axis is the median normal of the scan, so no assumption about the
file's axes is needed.

Teeth touch, so the contact ridge is convex, the sulcus leaks there, and two
crowns arrive as one region. Every region is then **stratified**: raised one
step at a time and relabelled, so a crown whose crown reaches the water is one
piece, and a region that still holds two peaks falls apart at the contact.
Every new piece is judged on its own.

A crown is judged **by size, not by shape**. Its size is its margin circle.
Vertex counts change with scan density, and outline compactness collapses at
every cusp of a real molar -- both are what made the old detector drop whole
teeth on real scans, and the density-free trick is that the same vertex-count
floor is read against the mesh's own spacing instead.

The one invariant that matters for the carve engine is preserved: **the margin
curve is the boundary of the region that is protected**, so a cut can never
reach the tooth it was told to spare.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyvista as pv
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geometry import edge_graph, smooth_scalar_field, vertex_normals
from .margin import resample_closed, snap_to_surface
from .segmentation import largest_loop, region_outline

__all__ = ["Tooth", "ToothMap", "detect_teeth", "downhill_clusters",
           "margin_compactness", "mean_curvature"]

MAX_TEETH = 22
MIN_LOOP_VERTICES = 8
CURVE_SPACING_MM = 0.4

#: The size filter is the **margin circle's diameter**.
#:
#: Vertex counts were wrong twice over. A fixed floor silently changes meaning
#: with scan density -- on a 0.25 mm scan a 5 mm incisor is ~450 vertices, under
#: the old 700-vertex floor, so the detector dropped the teeth hardest to see --
#: and real scans carry 20k-vertex patches of gingiva or palate that pass any
#: vertex ceiling. Outline compactness was wrong for the same family of reasons:
#: an outline grows with every convex cusp of a molar (H > 0 there is *not*
#: concave) and every noise ripple, so a perfectly good molar scored 0.22-0.27
#: against the old 0.45 and was thrown away whole. That is the "missing teeth"
#: a user sees: not a near miss on one tooth, but whole teeth dropped.
MIN_CROWN_DIAMETER_MM = 3.0
#: A molar is ~11 mm wide; an irregular patch of gingiva is larger. Real scans
#: have that patch in contact with several crowns, so no tooth can ever have a
#: bigger circle than this -- and the circle is far too large to be one.
MAX_CROWN_DIAMETER_MM = 15.0

#: Morphological operations measure their reach in millimetres, from the mesh
#: edge length. As a fixed ring count, a closing of 6 rings meant 0.9 mm on a
#: dense mesh and 4 mm on a sparse one -- enough to bridge two neighbouring
#: crowns. (Modern scans are 60-200 um spaced.) Coarse test fixtures widen
#: ``close_mm`` / ``min_crown_diameter_mm`` instead of making the product
#: defaults density-dependent again.
PINHOLE_CLOSE_MM = 0.9

#: Two pieces of one crown sit, in places, this close together. Nearer than
#: two neighbouring crowns touch -- and a crown and its neighbour's piece do
#: too, which is why closeness alone only says *a split happened*. Which side
#: of the split a piece belongs to comes from its downhill normal instead
#: (see ``downhill_clusters``).
GAP_MM = 1.2
GAP_FRACTION = 0.4          # fraction of a piece's vertices that must be close

#: Fraction of a crown's height the water is raised by, per stratification
#: step. A crown is one hill: raising the water over the contact ridge lifts
#: the ridge out of the picture and the neighbouring crown with it.
RAISE_FRACTION = 0.2
#: Stratification stops when a step raises the water by less than this.
RAISE_FLOOR_MM = 0.2
#: Fractions of the crown height the water is raised by, from the sulcus up.
#: The first level at which every crown is closed on its own is the answer.
FLOOD_STEPS = (0.05, 0.25, 0.5, 0.75, 0.9, 0.97)
#: Height of the crown tops: the upper quartile of the up-facing surface, so
#: that a few tall spikes cannot decide where the ladder starts.
CROWN_TOP_QUANTILE = 0.75
#: How much of the crown top's upward-ness the crown's slopes must keep: the
#: crown ends where the surface has turned this far away from the occlusal side.
FACE_FRACTION = 0.5
#: The lowest quarter of a crown's own heights is its sulcus, not its cap.
CROWN_FOOT_QUANTILE = 0.25
#: A crown is grown down from its dome one edge at a time, and a crown is
#: never wider than this in rings (30 mm of travel on a 0.15 mm scan).
MAX_GROW_RINGS = 400

#: An open region -- a gutter, a palate, the gingiva -- reaches the scan
#: border. A crown does not: it is closed in on every side. This is how the
#: size test rejects an unbounded piece without knowing its shape.
BORDER_MARGIN_MM = 0.75

#: Legacy vertex-count bounds, kept for callers that pass them explicitly.
#: They are converted to an equivalent circle diameter at run time.
MIN_TOOTH_VERTICES = 700
MAX_TOOTH_VERTICES = 30_000
PINHOLE_CLOSE_RINGS = 6

#: Cotangents on sliver triangles explode. Bounding them keeps the operator
#: stable without changing it on well-shaped triangles.
_COT_LIMIT = 100.0


@dataclass(frozen=True)
class Tooth:
    """One detected crown and its closed margin curve."""

    index: int              # 1-based, in arch order
    mask: np.ndarray        # (n,) bool, protected vertices
    curve: np.ndarray       # (k, 3) closed margin curve, on the surface
    center: np.ndarray      # (3,) occlusal centre, for the badge


class ToothMap:
    """The detected teeth plus a cheap click index.

    The KD-tree covers every crown vertex, not just the centre: a click near a
    tooth edge must still resolve to that tooth, not to its neighbour's centre.
    It is built once, at detection time, so a pick is O(log n).
    """

    def __init__(self, teeth: list[Tooth], V: np.ndarray) -> None:
        self.teeth: tuple[Tooth, ...] = tuple(teeth)
        self._tree: cKDTree | None = None
        self._owner = np.empty(0, np.int64)
        if not self.teeth:
            return
        V = np.asarray(V, np.float64)
        clouds = [V[np.flatnonzero(t.mask)] for t in self.teeth]
        keep = [c for c in clouds if len(c)]
        if not keep:
            return
        self._tree = cKDTree(np.vstack(keep))
        self._owner = np.concatenate(
            [np.full(len(c), t.index, np.int64) for c, t in zip(clouds, self.teeth)
             if len(c)])

    def __len__(self) -> int:
        return len(self.teeth)

    def __iter__(self):
        return iter(self.teeth)

    def by_index(self, index: int) -> Tooth | None:
        for tooth in self.teeth:
            if tooth.index == index:
                return tooth
        return None

    def pick(self, point: np.ndarray, max_mm: float = MAX_CROWN_DIAMETER_MM / 2) -> int | None:
        """Return the index of the crown nearest ``point``, or ``None``."""
        if self._tree is None:
            return None
        dist, j = self._tree.query(np.asarray(point, np.float64))
        if not np.isfinite(dist) or dist > max_mm:
            return None
        return int(self._owner[j])


def mean_curvature(V: np.ndarray, F: np.ndarray, *,
                   graph: csr_matrix | None = None,
                   smoothing_iterations: int = 20,
                   smoothing_lambda: float = 0.5) -> np.ndarray:
    """Signed mean curvature ``H`` in 1/mm, smoothed.

    Sign convention for meshes with outward normals: **convex is negative,
    concave is positive**. A sphere of radius R therefore returns ``-1/R``.
    Getting this backwards silently floods the cusps instead of the sulci, so
    it is asserted directly in the tests.

    The detector no longer thresholds ``H`` (see the module docstring); the
    field is kept because it is the natural way to inspect a scan, and the
    tests pin its sign convention down with it.
    """
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    if len(V) == 0 or len(F) == 0:
        raise ValueError("mean_curvature needs a non-empty mesh")

    n = len(V)
    normals = vertex_normals(V, F)
    tri = V[F]

    def cotangent(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        u, v = b - a, c - a
        cross = np.linalg.norm(np.cross(u, v), axis=1)
        raw = np.einsum("ij,ij->i", u, v) / np.maximum(cross, 1e-12)
        return np.clip(raw, -_COT_LIMIT, _COT_LIMIT)

    # weight on edge (j, k) is half the cotangent of the angle at i
    w0 = cotangent(tri[:, 0], tri[:, 1], tri[:, 2])
    w1 = cotangent(tri[:, 1], tri[:, 2], tri[:, 0])
    w2 = cotangent(tri[:, 2], tri[:, 0], tri[:, 1])
    i0, i1, i2 = F[:, 0], F[:, 1], F[:, 2]
    rows = np.r_[i1, i2, i2, i0, i0, i1]
    cols = np.r_[i2, i1, i0, i2, i1, i0]
    data = 0.5 * np.r_[w0, w0, w1, w1, w2, w2]
    laplacian = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    degree = np.asarray(laplacian.sum(axis=1)).ravel()
    laplacian = (laplacian - coo_matrix(
        (degree, (np.arange(n), np.arange(n))), shape=(n, n)).tocsr()).tocsr()

    face_area = _triangle_areas(V, F)
    vertex_area = np.zeros(n)
    for k in range(3):
        np.add.at(vertex_area, F[:, k], face_area / 3.0)

    H = np.einsum("ij,ij->i", laplacian @ V, normals) / (
        2.0 * np.maximum(vertex_area, 1e-9))
    g = edge_graph(V, F) if graph is None else graph
    return smooth_scalar_field(H, g, iterations=smoothing_iterations,
                               lam=smoothing_lambda)


def margin_compactness(curve: np.ndarray) -> float:
    """Isoperimetric ratio ``4*pi*A/P^2`` of a closed curve, in ``[0, 1]``.

    Reported for diagnostics only. It is **not** a crown test any more: see the
    module docstring for why a real molar fails it.
    """
    points = np.asarray(curve, np.float64)
    if len(points) < 3:
        return 0.0
    centred = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    x = centred @ axes[0]
    y = centred @ axes[1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    closed = np.vstack((points, points[:1]))
    perimeter = float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())
    if perimeter <= 0.0:
        return 0.0
    return float(4.0 * np.pi * area / (perimeter * perimeter))


def downhill_clusters(normals: np.ndarray, up: np.ndarray) -> int:
    """How many *opposite* downhill directions a piece has: 1 or 2.

    The downhill direction of a crown point is the part of its normal
    perpendicular to ``up`` -- the way water runs off. A plain crown is domed:
    its downhill directions agree up to the scan's own tilt, and that majority
    is the main cluster. A crest falls off on two nearly opposite sides, so
    the points aiming away from the main cluster form a large, tight group
    opposite to it. Only then is the answer 2.

    A crown and its neighbour's piece are the two sides of one split crest:
    their downhill normals are opposite, which is how the detector knows which
    pieces belong to the same tooth.
    """
    N = np.asarray(normals, np.float64)
    up = np.asarray(up, np.float64)
    up = up / max(float(np.linalg.norm(up)), 1e-12)
    D = N - (N @ up)[:, None] * up
    length = np.linalg.norm(D, axis=1)
    keep = length > 1e-3
    if keep.sum() < 10:
        return 1
    D = D[keep] / length[keep, None]

    main = D.mean(axis=0)
    main /= max(float(np.linalg.norm(main)), 1e-12)
    for _ in range(5):
        agree = D @ main > np.cos(np.deg2rad(60.0))
        if not agree.any():
            break
        nxt = D[agree].mean(axis=0)
        nxt /= max(float(np.linalg.norm(nxt)), 1e-12)
        if abs(float(nxt @ main)) < 1e-6:
            break
        main = nxt

    off = D[D @ main < -np.cos(np.deg2rad(60.0))]
    if len(off) < 0.25 * len(D):
        return 1
    other = off.mean(axis=0)
    other_norm = float(np.linalg.norm(other))
    if other_norm < 1e-9:
        return 1
    tight = float(np.mean(off @ (other / other_norm))) >= 0.8
    opposite = float((other / other_norm) @ main) <= -np.cos(np.deg2rad(15.0))
    return 2 if (tight and opposite) else 1


def detect_teeth(V: np.ndarray, F: np.ndarray, *,
                 min_crown_diameter_mm: float | None = None,
                 max_crown_diameter_mm: float = MAX_CROWN_DIAMETER_MM,
                 close_mm: float = PINHOLE_CLOSE_MM,
                 gap_mm: float = GAP_MM,
                 curve_spacing_mm: float = CURVE_SPACING_MM,
                 min_vertices: int | None = None,
                 max_vertices: int | None = None,
                 close_rings: int | None = None) -> ToothMap:
    """Detect the crowns of an arch scan.

    A couple of seconds on a 150k-vertex scan, off the UI thread. Returns an
    empty :class:`ToothMap` when the scan offers nothing tooth-shaped rather
    than raising -- a scan that cannot be segmented is a state the UI must
    survive.

    ``min_vertices`` / ``max_vertices`` are the old density-dependent size
    bounds. They are kept so old callers keep their intent: given, they are
    converted to an equivalent circle diameter through the mesh's own
    vertices-per-area. New code passes ``min_crown_diameter_mm`` instead.
    """
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    if len(V) < 4 or len(F) < 2:
        return ToothMap([], V)

    per_vertex = _area_per_vertex(V, F)
    lo_d, hi_d = MIN_CROWN_DIAMETER_MM, float(max_crown_diameter_mm)
    if min_crown_diameter_mm is not None:
        lo_d = float(min_crown_diameter_mm)
    if min_vertices is not None:
        lo_d = max(lo_d, _diameter_for_vertices(min_vertices, per_vertex))
    if max_vertices is not None:
        hi_d = min(hi_d, _diameter_for_vertices(max_vertices, per_vertex))
    hi_d = max(hi_d, lo_d + 1.0)

    graph = edge_graph(V, F)
    adjacency = _unit(graph)
    rings = int(close_rings) if close_rings is not None else _rings(close_mm, graph)

    normals = vertex_normals(V, F)
    up = _occlusal_axis(normals)
    lid = _height_along(V, up)
    # the scan's border, which no crown touches
    border = _border_vertices(V, up)
    # convexity is what makes a crown a crown; smoothed so noise cannot seed it
    curvature = mean_curvature(V, F, graph=graph, smoothing_iterations=10,
                               smoothing_lambda=0.5)

    def attempt(upper: bool) -> list[Tooth]:
        ctx = _Context(V=V, F=F, graph=graph, adjacency=adjacency, lid=lid,
                       normals=normals, up=up, rings=rings,
                       gap=float(gap_mm), lo_d=lo_d, hi_d=hi_d,
                       spacing=curve_spacing_mm, border=border,
                       curvature=curvature, ring_mm=_edge_mm(graph), upper=upper)
        # Waters are tried from just above the sulcus floor upwards, at
        # fractions of the height of the crown tops. Anchoring the ladder to
        # the Otsu line alone is not enough: on a flat scan that line sits
        # just under the crowns, and a ladder anchored there steps straight
        # over them.
        base = _flood_level(lid, ctx.drop)
        tops = float(np.quantile(lid[ctx.drop > 0.7], CROWN_TOP_QUANTILE)) \
            if (ctx.drop > 0.7).any() else float(lid.max())
        rise = max(tops - base, RAISE_FLOOR_MM)
        best: list[Tooth] = []
        for fraction in FLOOD_STEPS:
            water = base + fraction * rise
            found = _detect_from(ctx, water)
            if len(found) > len(best):
                best = found
            if len(found) >= 3:
                break
        return best

    teeth = attempt(True)
    if len(teeth) < 3:
        # Inverted normals put the occlusal side below the gingiva; flooding
        # from the other end is the same algorithm with the sign flipped.
        teeth = attempt(False)
    return ToothMap(teeth, V)


# --------------------------------------------------------------------- internals
@dataclass
class _Context:
    """Everything the piece passes need, computed once per scan."""

    V: np.ndarray
    F: np.ndarray
    graph: csr_matrix
    adjacency: csr_matrix
    lid: np.ndarray
    normals: np.ndarray
    up: np.ndarray
    rings: int
    gap: float
    lo_d: float
    hi_d: float
    spacing: float
    border: np.ndarray
    curvature: np.ndarray | None = None
    ring_mm: float = CURVE_SPACING_MM
    upper: bool = True

    @property
    def drop(self) -> np.ndarray:
        """Component of each normal along the occlusal axis: >0 means upright."""
        return self.normals @ (self.up if self.upper else -self.up)

    def side(self, mask: np.ndarray) -> int:
        """+1 when a piece falls off looking *up*, -1 looking down."""
        if not mask.any():
            return 1
        return 1 if float(np.median(self.drop[mask])) >= 0.0 else -1


def _unit(graph: csr_matrix) -> csr_matrix:
    adjacency = graph.copy()
    adjacency.data[:] = 1.0
    return adjacency


def _triangle_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    tri = V[F]
    return 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def _area_per_vertex(V: np.ndarray, F: np.ndarray) -> float:
    return float(_triangle_areas(V, F).sum() / max(len(V), 1))


def _diameter_for_vertices(vertices: float, area_per_vertex: float) -> float:
    """Diameter of the disc that ``vertices`` triangles cover.

    The nearest density-free reading of an old vertex count. A scan vertex
    owns ``area_per_vertex`` mm2 of surface on average, so ``n`` of them cover
    a disc of this diameter; the size test then compares that disc with the
    crown it was meant to describe.
    """
    area = max(float(vertices), 1.0) * max(area_per_vertex, 1e-12)
    return float(2.0 * np.sqrt(area / np.pi))


def _rings(distance_mm: float, graph: csr_matrix) -> int:
    edge = float(np.median(graph.data)) if graph.nnz else 1.0
    return max(1, int(round(distance_mm / max(edge, 1e-6))))


def _edge_mm(graph: csr_matrix) -> float:
    """One edge of the scan, in millimetres.

    Every local reach in this module is measured in edges but budgeted in
    millimetres, which is why nothing here changes when the scanner's
    resolution does.
    """
    return float(np.median(graph.data)) if graph.nnz else 0.1


def _occlusal_axis(normals: np.ndarray) -> np.ndarray:
    """The arch's own occlusal axis: the median normal of the scan.

    The median, not the mean: a handful of flipped or boundary normals must not
    tilt the water surface. No axis of the file is assumed.
    """
    return np.median(np.asarray(normals, np.float64), axis=0)


def _height_along(V: np.ndarray, axis: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if not np.isfinite(norm) or norm < 1e-9:
        return V[:, 2].copy()
    return V @ (axis / norm)


def _polydata(V: np.ndarray, F: np.ndarray) -> pv.PolyData:
    faces = np.ascontiguousarray(
        np.hstack((np.full((len(F), 1), 3), F)), dtype=np.int64)
    return pv.PolyData(np.ascontiguousarray(V, np.float64), faces)


def _flood_level(lid: np.ndarray, drop: np.ndarray) -> float:
    """Water line: where the crowns' footprint ends and their rise begins.

    A crown's top faces straight up (``drop > 0.7``) and its shoulders do not.
    Their heights form two groups -- the whole crown footprint below, the tops
    above -- and Otsu's split between them is the line a dentist reads as the
    margin. A quantile cannot work here: the right percentile moves with how
    much gingiva the scan happens to include, and the crown-to-top contrast is
    a property of the crowns alone.
    """
    good = np.isfinite(drop) & np.isfinite(lid)
    if good.sum() < 10:
        return float(np.median(lid))
    facing = good & (drop > 0.7)
    values = lid[facing] if facing.sum() >= 10 else lid[good]
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-6:
        return float(np.median(values))
    counts, edges = np.histogram(values, bins=128, range=(lo, hi))
    centres = 0.5 * (edges[:-1] + edges[1:])
    weight = counts.astype(np.float64)
    weight /= max(weight.sum(), 1.0)
    below = np.cumsum(weight)
    mean_below = np.cumsum(weight * centres)
    mean_all = mean_below[-1]
    shared = below * (1.0 - below)
    between = np.zeros_like(shared)
    ok = (shared > 1e-9) & (below > 1e-9) & (below < 1.0)
    # between-class variance of the split below this bin
    between[ok] = ((mean_all * below[ok] - mean_below[ok]) ** 2 / shared[ok])
    cut = int(np.argmax(between))
    return float(centres[cut])


def _border_vertices(V: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Vertices within ``BORDER_MARGIN_MM`` of the scan's border.

    The border is the bounding box of the scan in the arch's own frame: a
    crown, being surrounded by gingiva, never reaches it, while a gutter or a
    palate does. Measuring it in the frame of the arch rather than in the
    file's axes means a tilted scan is treated the same way.
    """
    axis = np.asarray(up, np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    d = np.array([1.0, 0.0, 0.0])
    if abs(float(axis @ d)) > 0.9:
        d = np.array([0.0, 1.0, 0.0])
    w = np.cross(axis, d)
    w /= max(float(np.linalg.norm(w)), 1e-12)
    v = np.cross(axis, w)
    frame = np.vstack((w, v, axis))
    coords = V @ frame.T
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    near = np.minimum(coords - lo, hi - coords)
    return np.all(near < BORDER_MARGIN_MM, axis=1)


def _components(adjacency: csr_matrix, mask: np.ndarray) -> list[np.ndarray]:
    """Connected pieces of ``mask``, largest first."""
    keep = np.asarray(mask, bool)
    if not keep.any():
        return []
    sub = adjacency.multiply(keep[:, None]).multiply(keep[None, :]).tocsr()
    count, labels = connected_components(sub, directed=False)
    labels = np.asarray(labels, np.int64)
    sizes = np.bincount(labels[keep], minlength=count)
    order = np.argsort(sizes)[::-1]
    return [keep & (labels == int(i)) for i in order if sizes[i] > 0]


def _detect_from(ctx: _Context, level: float) -> list[Tooth]:
    """Find every crown top above ``level``, then grow its margin.

    A crown top is a surface that faces up and stands above its own
    surroundings -- the only part of a crown a scan always resolves. The
    margin is where that crown falls into its sulcus: walk downhill from the
    top, on the surface, and stop where the surface turns away from the
    occlusal axis.

    Tops of different teeth are not the same height (an incisor's cusp is
    1.5 mm above its sulcus, a molar's shoulder 6 mm), and a flat water plane
    cannot tell a neighbouring crown from its neighbour. Growing from the top
    with a local stop does not care.
    """
    tops = _crown_tops(ctx, level)
    teeth: list[Tooth] = []
    claimed = np.zeros(len(ctx.lid), bool)
    for top in tops:
        if len(teeth) >= MAX_TEETH:
            break
        region = _grow_crown(ctx, top)
        region &= ~claimed
        if region.sum() < MIN_LOOP_VERTICES:
            continue
        radius = _size_radius(ctx, region)
        if not (ctx.lo_d / 2.0 <= radius <= ctx.hi_d / 2.0):
            continue
        tooth = _make_tooth(ctx, region, len(teeth) + 1)
        if tooth is None:
            continue
        teeth.append(tooth)
        claimed |= tooth.mask
    return _number_in_arch_order(teeth)


def _crown_tops(ctx: _Context, level: float) -> list[int]:
    """One seed per crown: every convex hill, strongest first.

    A crown is the one thing on an arch that bulges: its centre of curvature
    faces away from the surface, and the sulcus around it is concave. The
    gingiva between two crowns bulges *downwards*, so the crowns are the
    minima of ``H`` -- not the highest points, since on a flat scan the gum
    line is as high as an incisor's shoulder.

    A hill is a plateau of equal curvature, so the seeds are the local minima
    of ``H`` itself, one vertex at a time, which also splits two crowns that
    touch into two seeds.
    """
    if ctx.curvature is None:
        return []
    H = ctx.curvature
    down = np.asarray(ctx.adjacency @ H).ravel() / np.maximum(
        np.asarray(ctx.adjacency.sum(axis=1)).ravel(), 1.0)
    hills = (H <= down) & (H < 0.0) & (ctx.lid > level) & ~ctx.border
    if not hills.any():
        return []
    # strongest first: the sharpest convexity is a crown's own dome
    order = np.argsort(H[hills])
    return np.flatnonzero(hills)[order].tolist()


def _grow_crown(ctx: _Context, seed: int) -> np.ndarray:
    """The crown around ``seed``: grown down from its dome to its sulcus.

    Water poured on a crown runs down its slopes and stops in the sulcus,
    where the surface turns concave and rises again toward the neighbour.
    So the walk goes downhill on the surface, one edge at a time, and halts
    where ``H`` turns concave *and* stays so: a cusp notch turns concave for
    a vertex or two, a sulcus turns concave all the way round.

    Everything here is local to one crown. No water plane, no global
    threshold, nothing that changes with the scan's density.
    """
    n = len(ctx.lid)
    H = ctx.curvature if ctx.curvature is not None else np.zeros(n)
    adjacency = ctx.adjacency
    grown = np.zeros(n, bool)
    grown[seed] = True
    previous_R = (adjacency.dot(grown.astype(np.float64)) > 0) & ~grown
    for _ in range(MAX_GROW_RINGS):
        grown |= previous_R
        halo = (adjacency.dot(grown.astype(np.float64)) > 0) & ~grown
        if not halo.any():
            break
        # concave means the surface has turned away: the sulcus is here
        previous_R = halo & (H <= 0.0)
        # a hill's slope lowers the height; this also keeps a walk from
        # climbing over a contact ridge into the neighbour
        previous_R &= ctx.lid >= ctx.lid[grown].min() - ctx.ring_mm
        if not previous_R.any():
            break
    return grown


def _size_radius(ctx: _Context, part: np.ndarray) -> float:
    """Margin circle radius of a dry piece, in millimetres.

    The margin circle of a crown is the largest circle that still fits inside
    it: the farthest a crown vertex is from anything that is not that crown --
    a neighbour, the gingiva, the sulcus. A crown is closed in on every side,
    so its radius is bounded; a gutter or a palate runs to the border, which
    ``_accept`` rejects first. No shape is assumed: a molar's cusps, a channel
    and an incisor edge all measure the same way.
    """
    inside = np.flatnonzero(part)
    if inside.size == 0:
        return 0.0
    outside = np.flatnonzero(~part)
    if outside.size == 0:
        return np.inf
    tree = cKDTree(ctx.V[outside])
    dist, _ = tree.query(ctx.V[inside], k=1)
    dist = np.asarray(dist, np.float64)
    dist[~np.isfinite(dist)] = np.inf
    return float(np.median(dist) * 2.0)


def _make_tooth(ctx: _Context, piece: np.ndarray, index: int) -> Tooth | None:
    """Turn one crown piece into a tooth with a closed, snapped margin curve.

    The mask is filled and smoothed first and its outline is taken, so the
    curve is the boundary of exactly the protected region. The carve engine
    freezes both, which is what stops a cut from reaching the tooth.
    """
    mask = _smooth_mask(piece, ctx.adjacency, ctx.rings)
    if mask.sum() < MIN_LOOP_VERTICES:
        return None

    loop = largest_loop(region_outline(ctx.F, mask))
    if loop is None or len(loop) < MIN_LOOP_VERTICES:
        return None
    points = ctx.V[np.asarray(loop, np.int64)]
    try:
        refined = resample_closed(points, ctx.spacing)
        curve = snap_to_surface(refined, ctx.V)
    except ValueError:
        # a one-vertex-wide ridge has no resamplable outline: the block itself
        # is then the margin, which is still a closed curve on the surface.
        curve = points
    if curve is None or len(curve) < 3:
        return None

    # the badge goes on the crown's own dome: the most convex point of the
    # piece, not of the whole scan
    if ctx.curvature is not None:
        centre_index = int(np.flatnonzero(mask)[np.argmin(ctx.curvature[mask])])
    else:
        centre_index = int(np.flatnonzero(mask)[np.argmax(ctx.lid[mask])])
    return Tooth(index=index, mask=mask, curve=curve, center=ctx.V[centre_index])


def _smooth_mask(mask: np.ndarray, adjacency: csr_matrix, rings: int) -> np.ndarray:
    """Fill pinholes and smooth the rim of a crown mask, without ever leaving it.

    Dilating an *empty* neighbourhood at the scan border would run off the
    mesh, and eroding the same number of rings would then eat a large part of
    the crown, so both directions are clipped to the piece's own extent: a
    crown may lose a ragged rim, never a lobe.
    """
    m = np.asarray(mask, bool)
    for _ in range(max(int(rings), 1)):
        grown = np.asarray(adjacency @ m.astype(np.float64)).ravel() > 0
        filled = m | grown
        if filled.sum() > 2.0 * m.sum():
            break                     # about to swallow the neighbourhood
        m = filled
    for _ in range(max(int(rings), 1)):
        grown = np.asarray(adjacency @ m.astype(np.float64)).ravel() > 0
        eroded = m & grown
        if eroded.sum() < 0.5 * m.sum():
            break
        m = eroded
    return m


def _close(mask: np.ndarray, adjacency: csr_matrix, rings: int) -> np.ndarray:
    """Close pinholes in a mask: dilate then erode, ``rings`` steps each."""
    m = np.asarray(mask, bool)
    for _ in range(max(int(rings), 1)):
        m = np.asarray(adjacency @ m.astype(np.float64)).ravel() > 0
    for _ in range(max(int(rings), 1)):
        grown = np.asarray(adjacency @ m.astype(np.float64)).ravel() > 0
        m = m & grown
    return m


def _number_in_arch_order(teeth: list[Tooth]) -> list[Tooth]:
    """Renumber 1..n by walking the arch, not by raw coordinate order.

    A walk needs no assumption about which axis the scan is aligned to: start
    at the crown furthest from the arch centre (an end tooth) and repeatedly
    step to the nearest unvisited crown.
    """
    if len(teeth) <= 2:
        return [Tooth(index=i + 1, mask=t.mask, curve=t.curve, center=t.center)
                for i, t in enumerate(teeth)]

    centers = np.vstack([t.center for t in teeth])
    centre = centers.mean(axis=0)
    start = int(np.argmax(np.linalg.norm(centers - centre, axis=1)))
    order = [start]
    remaining = set(range(len(teeth))) - {start}
    while remaining:
        last = centers[order[-1]]
        nxt = min(remaining, key=lambda j: float(np.linalg.norm(centers[j] - last)))
        order.append(nxt)
        remaining.discard(nxt)

    return [Tooth(index=i + 1, mask=teeth[j].mask, curve=teeth[j].curve,
                  center=teeth[j].center)
            for i, j in enumerate(order)]
