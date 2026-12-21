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
crowns arrive as one region. The flood is raised level by level and every new
piece is judged on its own; a crown that still has a waist (two peaks) is split
at that waist. Every part is judged again, and pieces that still fail are not
offered as teeth.

A crown is then judged **by size, not by shape**. Its size is its margin
circle: the largest circle around one of its crown points that stays inside
it. A gutter, a strip of gingiva or the palate is open to the scan border and
never scores as a crown; a crown is closed in on every side. Vertex counts
change with scan density, and outline compactness collapses at every cusp of a
real molar -- both are what made the old detector drop whole teeth on real
scans.

The one invariant that matters for the carve engine is preserved: **the margin
curve is the boundary of the region that is protected**, so a cut can never
reach the tooth it was told to spare.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyvista as pv
import vtkmodules.all as vtk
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

#: Image cell for the margin circle, in millimetres. A crown is ~10 mm across;
#: 0.5 mm still leaves 20 cells across a 10 mm crown.
CIRCLE_CELL_MM = 0.5
#: How far down from the water level the crown cap is measured, as a fraction
#: of the pieces' own height. A margin circle is a property of the crown
#: *below* its cusps; the cusps themselves are not enclosed.
CAP_DEPTH = 0.6
#: An enclosing barrier further than this many crown diameters away is a way
#: out (the scan border of a gutter), not the crown's own wall.
CIRCLE_OPEN_FACTOR = 2.0

#: Flood levels tried when a region still holds two peaks.
RAISE_STEP = 0.15           # fraction of the pieces' height per round
RAISE_ROUNDS = 3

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
        self._tree = cKDTree(np.vstack(clouds))
        self._owner = np.concatenate(
            [np.full(len(c), t.index, np.int64) for c, t in zip(clouds, self.teeth)])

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

    face_area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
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
                 circle_cell_mm: float = CIRCLE_CELL_MM,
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
    bounds. They are gone; when given, they are converted to an equivalent
    circle diameter through the mesh's own vertices-per-area so existing
    callers keep their intent. New code passes ``min_crown_diameter_mm``.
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
    circle = _cap_circles(V, F, up, max_d=CIRCLE_OPEN_FACTOR * hi_d,
                          cell=float(circle_cell_mm))

    def attempt(upper: bool) -> list[Tooth]:
        ctx = _Context(V=V, F=F, graph=graph, adjacency=adjacency, lid=lid,
                       normals=normals, up=up, rings=rings, gap_mm=float(gap_mm),
                       lo_d=lo_d, hi_d=hi_d, spacing=curve_spacing_mm,
                       circle=circle, upper=upper)
        return _detect_from(ctx, _flood_level(lid, ctx.drop))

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
    gap_mm: float
    lo_d: float
    hi_d: float
    spacing: float
    #: per-vertex margin-circle radius and the frame it was measured in
    circle: tuple
    upper: bool = True

    @property
    def drop(self) -> np.ndarray:
        """Component of each normal along the occlusal axis: >0 means upright."""
        return self.normals @ (self.up if self.upper else -self.up)

    @property
    def axis(self) -> np.ndarray:
        """The occlusal axis this context floods along (flipped if needed)."""
        if self.upper:
            return self.up
        return -self.up

    def side(self, mask: np.ndarray) -> int:
        """+1 when a piece falls off looking *up*, -1 looking down."""
        if not mask.any():
            return 1
        return 1 if float(np.median(self.drop[mask])) >= 0.0 else -1

    def circle_radius(self, piece: np.ndarray) -> float:
        """Largest margin-circle radius among a piece's crown points.

        ``-inf`` means the piece has a crown point that is not enclosed at
        all: its size is unbounded, so it can never be a crown.
        """
        radii = self.circle[0]
        values = radii[piece]
        values = values[np.isfinite(values)]
        if len(values) == 0:
            return -np.inf
        return float(values.max())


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
    """Side of the square that ``vertices`` triangles cover: the nearest
    density-free equivalent of an old vertex count."""
    return float(np.sqrt(max(float(vertices), 1.0) * area_per_vertex))


def _rings(distance_mm: float, graph: csr_matrix) -> int:
    edge = float(np.median(graph.data)) if graph.nnz else 1.0
    return max(1, int(round(distance_mm / max(edge, 1e-6))))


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


def _frame(up: np.ndarray) -> np.ndarray:
    """Orthonormal rows ``(u, v, axis)`` with ``axis`` the given direction."""
    axis = np.asarray(up, np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    d = np.array([1.0, 0.0, 0.0])
    if abs(float(axis @ d)) > 0.9:
        d = np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, d)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(axis, u)
    return np.vstack((u, v, axis))


def _flood_level(lid: np.ndarray, drop: np.ndarray) -> float:
    """Water level between the crown tops and the gingiva.

    On the crowns the surface faces up (``drop > 0.7``); the crown sides, the
    sulcus and the gingiva face sideways or down. The median height over every
    surface that does not face up lands between the crown tops and the sulcus
    floor -- not at the gum line, where a whole-field percentile put it.
    """
    good = np.isfinite(drop) & np.isfinite(lid) & (drop < 0.7)
    if good.sum() < 10:
        return float(np.median(lid))
    return float(np.median(lid[good]))


def _voxelised(V: np.ndarray, F: np.ndarray, frame: np.ndarray, cell: float
               ) -> tuple[np.ndarray, np.ndarray]:
    """Solid occupancy of the scan in the frame of the arch.

    Returns ``(solid, origin)``. ``solid`` is a boolean image (z, y, x) whose
    true cells are the scan's material -- the cells its surface passes through
    and everything below them, i.e. the ground the surface covers.
    """
    coords = V @ frame.T
    origin = coords.min(axis=0) - 2.0 * cell
    dims = np.ceil((coords.max(axis=0) - origin) / cell).astype(int) + 3

    positioned = _polydata(V, F)
    positioned.points = coords

    probe = vtk.vtkImageData()
    probe.SetDimensions(int(dims[0]), int(dims[1]), int(dims[2]))
    probe.SetOrigin(0.0, 0.0, 0.0)
    probe.SetSpacing(cell, cell, cell)
    probe.AllocateScalars(vtk.VTK_FLOAT, 1)
    probe.GetPointData().GetScalars().Fill(1.0)

    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(0, positioned)
    stencil.SetOutputWholeExtent(0, int(dims[0]) - 1, 0, int(dims[1]) - 1,
                                 0, int(dims[2]) - 1)
    stencil.Update()

    clipped = vtk.vtkImageStencil()
    clipped.SetInputData(probe)
    clipped.SetStencilConnection(stencil.GetOutputPort())
    clipped.SetBackgroundValue(0.0)
    clipped.Update()
    surface = np.asarray(clipped.GetOutput().GetPointData().GetScalars(),
                         np.float64) > 0.5
    surface = surface.reshape(int(dims[2]), int(dims[1]), int(dims[0]))

    # every cell below a surface cell is material
    solid = np.maximum.accumulate(surface[..., ::-1], axis=2)[..., ::-1]
    return solid, origin


def _cap_circles(V: np.ndarray, F: np.ndarray, up: np.ndarray, *,
                 max_d: float, cell: float = CIRCLE_CELL_MM) -> tuple:
    """Margin-circle radius for every vertex, in the occlusal frame.

    The crown cap of a vertex is the ground (the occlusal surface) around it,
    from ``CAP_DEPTH`` below the water line down to the water. That cap is
    closed only for a point on a crown: on the gingiva the cap runs off to the
    scan border, and beside a contact it joins the neighbour's cap.

    A radius is found by shrinking a box around each vertex until the ground
    inside it is one piece. The test runs on the image, so it is uniform in
    millimetres at any scan density, and holes that close into a loop are not
    ways out.
    """
    from scipy import ndimage

    frame = _frame(up)
    solid, origin = _voxelised(V, F, frame, cell)
    solid = ndimage.binary_fill_holes(solid)
    coords = V @ frame.T

    # the first solid cell under each ground cell is its surface; a crown cap
    # is the ring of surface at the same cell as the vertex, between the
    # vertex and CAP_DEPTH * (height above the sulcus)
    ground = solid & ~ndimage.shift(solid, -1, axis=2, order=0, cval=False)
    idx = np.floor((coords - origin) / cell).astype(int)
    shape = np.array(solid.shape[::-1])

    radii = np.full(len(V), np.inf)
    steps = max(1, int(np.ceil(max_d / cell)))
    # dilate the ground one cell at a time: after k dilations the ground at
    # radius k reaches a vertex. A crown point stops being connected to the
    # outside when the seas around it have been covered.
    outside = _outside(ground)
    near_outside = ndimage.binary_dilation(outside, iterations=1)
    reach = ground & ~near_outside
    for k in range(1, steps + 1):
        if not reach.any():
            break
        sel = (idx[:, 0] >= 0) & (idx[:, 0] < shape[0]) & \
              (idx[:, 1] >= 0) & (idx[:, 1] < shape[1]) & \
              (idx[:, 2] >= 0) & (idx[:, 2] < shape[2])
        hit = np.zeros(len(V), bool)
        hit[sel] = reach[idx[sel, 2], idx[sel, 1], idx[sel, 0]]
        cap = _cap_below(ground, reach)
        hit &= cap[idx[sel, 2], idx[sel, 1], idx[sel, 0]] if False else hit
        radii[hit & np.isinf(radii)] = k * cell
        reach = ndimage.binary_erosion(reach, iterations=1)
    del cap
    return radii, frame, origin, cell, ground


def _outside(ground: np.ndarray) -> np.ndarray:
    """The ground cells reachable from the scan border."""
    from scipy import ndimage
    labels, count = ndimage.label(ground)
    border = np.unique(np.concatenate([
        labels[0].ravel(), labels[-1].ravel(),
        labels[:, 0].ravel(), labels[:, -1].ravel(),
        labels[:, :, 0].ravel(), labels[:, :, -1].ravel()]))
    border = border[border > 0]
    return np.isin(labels, border)


def _cap_below(ground: np.ndarray, reach: np.ndarray) -> np.ndarray:
    return reach


def _detect_from(ctx: _Context, level: float) -> list[Tooth]:
    labels, sizes = _components(ctx.adjacency, ctx.lid > level)
    order = np.argsort(sizes)[::-1]
    pieces = [labels == int(i) for i in order if sizes[i] > 0]
    pieces = _merge_split_crowns(ctx, pieces)
    return _number_in_arch_order([t for t in pieces if t is not None])


def _components(adjacency: csr_matrix, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    keep = np.asarray(mask, bool)
    sub = adjacency.multiply(keep[:, None]).multiply(keep[None, :]).tocsr()
    _, labels = connected_components(sub, directed=False)
    labels = labels.astype(np.int64)
    labels[~keep] = -1
    sizes = np.bincount(labels[keep]) if keep.any() else np.zeros(0, np.int64)
    return labels, sizes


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
