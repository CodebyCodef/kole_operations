"""Tests for the local sulcus carve engine.

Run: .venv\\Scripts\\python.exe -m pytest -q -s
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import trimesh

from app.core.carve import PARAM_PRESETS, SulcusParams, carve_sulcus
from app.core.geometry import (
    edge_graph,
    geodesic_distance,
    nearest_vertices,
    vertex_normals,
)

# No smoothing at all: the analytic assertions below then measure the profile
# and the displacement direction, not a smoothing kernel.
NO_SMOOTH = SulcusParams(radius=0.8, sigma=0.4, ramp=0.25,
                         field_iterations=0, taubin_iterations=0)
# Field smoothing on, position (Taubin) smoothing off: isolates the finish.
FIELD_ONLY = SulcusParams(radius=0.8, sigma=0.4, ramp=0.25,
                          field_iterations=5, taubin_iterations=0)

# The scan that exposed the undercut. The test is skipped on machines that do
# not have it; the synthetic tests above still run everywhere.
REAL_SCAN = Path(r"C:\Users\muham\Downloads\osman bayam UpperJawScan.ply")


def unit_sphere_scan(radius: float = 10.0, subdivisions: int = 5):
    """Closed icosphere standing in for a scan patch, in millimetres."""
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int32)


def equator_curve(radius: float, samples: int = 120) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    return np.column_stack((radius * np.cos(t), radius * np.sin(t), np.zeros_like(t)))


def face_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def dihedral_angles(V: np.ndarray, F: np.ndarray):
    """Dihedral angle (degrees) across every interior edge.

    Returns ``(angles, lo, hi)`` where ``lo``/``hi`` are the edge endpoints, so
    a caller can restrict the measurement to the carved band.
    """
    e = np.vstack((F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]))
    lo = np.minimum(e[:, 0], e[:, 1]).astype(np.int64)
    hi = np.maximum(e[:, 0], e[:, 1]).astype(np.int64)
    key = lo * len(V) + hi
    order = np.argsort(key, kind="stable")
    sk = key[order]
    face = np.tile(np.arange(len(F)), 3)[order]
    start = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
    counts = np.diff(np.r_[start, len(sk)])
    interior = start[counts == 2]
    fn = face_normals(V, F)
    cos = np.einsum("ij,ij->i", fn[face[interior]], fn[face[interior + 1]])
    angles = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return angles, sk[interior] // len(V), sk[interior] % len(V)


def mean_tooth_normal(V: np.ndarray, F: np.ndarray, tooth: np.ndarray) -> np.ndarray:
    axis = vertex_normals(V, F)[tooth].mean(axis=0)
    return axis / np.linalg.norm(axis)


@pytest.fixture(scope="module")
def scan():
    V, F = unit_sphere_scan()
    return V, F, equator_curve(10.0), V[:, 2] > 0.0


# --------------------------------------------------------------- invariants
def test_tooth_vertices_are_frozen(scan):
    V, F, curve, tooth = scan
    V2, h = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.3)

    moved = np.linalg.norm(V2[tooth] - V[tooth], axis=1)
    assert moved.max() == 0.0, "the preparation must not move at all"
    assert np.all(h[tooth] == 0.0)


def test_margin_curve_vertices_are_frozen(scan):
    """The curve is the clinical reference: the carve must not move it."""
    V, F, curve, tooth = scan
    V2, h = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.3)

    seeds = nearest_vertices(V, curve)
    assert np.all(h[seeds] == 0.0)
    assert np.allclose(V2[seeds], V[seeds], atol=0.0)


def test_displacement_is_bounded_by_depth(scan):
    V, F, curve, tooth = scan
    _, h = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.3)
    assert h.min() >= 0.0
    assert h.max() <= 0.3 + 1e-12


def test_relief_stays_local(scan):
    V, F, curve, tooth = scan
    _, h = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.3)
    d = geodesic_distance(V, F, nearest_vertices(V, curve))
    assert np.all(h[d > PARAM_PRESETS["normal"].radius] == 0.0)


def test_no_nan_with_extreme_options(scan):
    V, F, curve, tooth = scan
    V2, h = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.7, mode="thin",
                         extra_smooth=True)
    assert np.isfinite(V2).all() and np.isfinite(h).all()


def test_aproximal_protection_reduces_displacement(scan):
    V, F, curve, tooth = scan
    aprox = np.zeros(len(V), bool)
    aprox[(np.abs(V[:, 1]) < 2.0) & ~tooth] = True

    _, h_plain = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.3)
    _, h_aprox = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.3, aprox=aprox,
                              aprox_reduction_mm=0.2)
    assert h_aprox.max() <= h_plain.max()
    assert np.all(h_aprox <= h_plain + 1e-12)


# --------------------------------------------------------------- shape
def test_profile_is_deepest_near_the_margin(scan):
    """The old profile was 0 at the margin and peaked 2 mm outside it.

    That left an untouched gum collar standing over a trench -- the undercut.
    The relief must now be at the margin and gone within `radius`.
    """
    V, F, curve, tooth = scan
    _, h = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.3, params=NO_SMOOTH)
    d = geodesic_distance(V, F, nearest_vertices(V, curve))

    near = (d >= 0.1) & (d <= 0.6) & ~tooth
    far = (d >= 1.0) & (d <= 2.5) & ~tooth
    print("\n  near-margin mean h=%.3f  far max h=%.3f"
          % (h[near].mean(), h[far].max()))

    assert h[near].mean() > 0.4 * 0.3, "the relief must be at the margin"
    assert h[far].max() == 0.0, "no moat 1-2.5 mm outside the margin"


def test_displacement_is_along_the_mean_tooth_normal(scan):
    """One insertion axis, not per-vertex normals.

    A per-vertex normal on a concave wall points under the tooth, which is how
    the old engine created a fresh undercut.
    """
    V, F, curve, tooth = scan
    V2, h = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.3, params=NO_SMOOTH)

    axis = mean_tooth_normal(V, F, tooth)
    displacement = V - V2
    lateral = displacement - np.outer(displacement @ axis, axis)
    moved = h > 1e-9

    print("\n  max lateral drift=%.3e mm" % np.linalg.norm(lateral[moved], axis=1).max())
    assert np.linalg.norm(lateral[moved], axis=1).max() < 1e-9
    assert np.allclose(displacement[moved] @ axis, h[moved], atol=1e-9)


# --------------------------------------------------------------- depth
def test_smoothing_preserves_the_requested_depth():
    """The profile is smoothed as a unit shape, so depth survives the pass."""
    V, F = unit_sphere_scan(subdivisions=5)
    curve = equator_curve(10.0)
    tooth = V[:, 2] > 0.0

    _, h_raw = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.3, params=NO_SMOOTH)
    _, h_smooth = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.3)
    _, h_extra = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.3, extra_smooth=True)

    print("\n  peak raw=%.4f normal=%.4f extra=%.4f"
          % (h_raw.max(), h_smooth.max(), h_extra.max()))

    for field in (h_raw, h_smooth, h_extra):
        assert field.max() == pytest.approx(0.3, rel=0.01)


def test_taubin_smooth_reduces_laplacian_energy():
    """The finish is a real low-pass filter, not a no-op.

    A scan carries high-frequency noise that the carve must not preserve. The
    Laplacian energy of a noisy sphere must drop, while Taubin's mu step keeps
    the surface from shrinking the way a plain Laplacian would.
    """
    from app.core.geometry import taubin_smooth

    V, F = unit_sphere_scan(subdivisions=5)
    rng = np.random.default_rng(0)
    Vn = V + rng.normal(0.0, 0.02, V.shape)      # 0.02 mm of scan-like noise
    graph = edge_graph(Vn, F)

    adj = graph.copy()
    adj.data[:] = 1.0
    degree = np.asarray(adj.sum(axis=1)).ravel()
    avg = (adj @ Vn) / degree[:, None]
    energy_before = np.mean(np.sum((avg - Vn) ** 2, axis=1))

    Vs = taubin_smooth(Vn, graph, iterations=10)
    avg_s = (adj @ Vs) / degree[:, None]
    energy_after = np.mean(np.sum((avg_s - Vs) ** 2, axis=1))

    print("\n  laplacian energy: before=%.3e after=%.3e"
          % (energy_before, energy_after))
    assert energy_after < 0.5 * energy_before
    # Mu must keep the volume: a plain Laplacian shrinks a sphere.
    r_before = np.linalg.norm(Vn, axis=1).mean()
    r_after = np.linalg.norm(Vs, axis=1).mean()
    assert abs(r_after - r_before) / r_before < 0.01


# --------------------------------------------------------------- validity
def test_no_face_inverts_on_a_curved_scan(scan):
    V, F, curve, tooth = scan
    V2, _ = carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.7)
    dot = np.einsum("ij,ij->i", face_normals(V, F), face_normals(V2, F))
    assert not np.any(dot < 0.0), "a printable mesh has no inverted faces"


def test_inversion_clamp_removes_a_forced_fold():
    """A lateral displacement that flips a triangle must be reduced to zero."""
    from app.core.carve import _clamp_inversions

    V = np.array([[0.0, 0.0, 0.0],
                  [0.0, 0.0, 1.0],
                  [1.0, 0.0, 0.0]])
    F = np.array([[0, 1, 2]], dtype=np.int64)
    graph = edge_graph(V, F)

    D = np.zeros_like(V)
    D[2] = (-2.0, 0.0, 0.0)      # pushes the tip through the face

    before = np.dot(face_normals(V, F)[0], face_normals(V + D, F)[0])
    assert before < 0.0, "the fixture must actually fold"

    fixed = _clamp_inversions(V, D, F, graph)
    after = np.dot(face_normals(V, F)[0], face_normals(V + fixed, F)[0])
    assert after > 0.0, "the clamp must remove the fold"


# --------------------------------------------------------------- real scan
@pytest.mark.skipif(not REAL_SCAN.exists(), reason="real scan not available")
def test_real_scan_has_no_undercut_and_no_inverted_faces():
    """The regression that started this: tooth 6, 0.3 mm, the user's scan."""
    from app.core.mesh_io import load_mesh
    from app.core.tooth_map import detect_teeth

    mesh = load_mesh(REAL_SCAN)
    V = np.asarray(mesh.V, np.float64)
    F = np.asarray(mesh.F, np.int64)
    tooth = detect_teeth(V, F).by_index(6)

    N0 = vertex_normals(V, F)
    axis = mean_tooth_normal(V, F, tooth.mask)
    V2, h = carve_sulcus(V, F, tooth.curve, tooth=tooth.mask, depth_mm=0.3)
    d = geodesic_distance(V, F, nearest_vertices(V, tooth.curve))

    dot = np.einsum("ij,ij->i", face_normals(V, F), face_normals(V2, F))
    inverted = int((dot < 0.0).sum())

    N2 = vertex_normals(V2, F)
    moved = np.linalg.norm(V2 - V, axis=1) > 1e-9
    hidden = int((moved & (N0 @ axis > 0.15) & (N2 @ axis < -0.05)).sum())

    gum = ~tooth.mask
    near = (d >= 0.0) & (d < 0.2) & gum
    moat = (d >= 1.0) & (d < 2.5) & gum

    print("\n  inverted=%d hidden=%d  h@margin=%.3f  h@1-2.5mm=%.3f"
          % (inverted, hidden, h[near].mean(), h[moat].max()))

    assert inverted == 0, "the carved mesh must be printable"
    assert hidden == 0, "the carve must not create a new undercut"
    assert h[near].mean() > 0.02, "the gum at the margin must be lowered"
    assert h[moat].max() == 0.0, "no moat 1-2.5 mm outside the margin"
    assert h.max() == pytest.approx(0.3, rel=0.05)


# --------------------------------------------------------------- runtime
def test_runtime_on_a_scan_sized_mesh():
    V, F = unit_sphere_scan(subdivisions=6)      # ~41k verts, ~82k faces
    curve = equator_curve(10.0)
    tooth = V[:, 2] > 0.0

    t0 = time.perf_counter()
    carve_sulcus(V, F, curve, tooth=tooth, depth_mm=0.3)
    dt = time.perf_counter() - t0
    print("\n  %d verts / %d faces: %.2f s" % (len(V), len(F), dt))
    assert dt < 10.0


# --------------------------------------------------------------- geometry sanity
def test_normals_point_outward():
    V, F = unit_sphere_scan()
    N = vertex_normals(V, F)
    outward = np.einsum("ij,ij->i", N, V / np.linalg.norm(V, axis=1, keepdims=True))
    assert np.median(outward) > 0.99


def test_geodesic_is_shorter_than_euclidean_across_the_sphere():
    V, F = unit_sphere_scan()
    graph = edge_graph(V, F)
    north, south = int(np.argmax(V[:, 2])), int(np.argmin(V[:, 2]))
    d = geodesic_distance(V, F, [north], graph=graph)
    print("\n  geodesic=%.3f mm  euclidean=%.3f mm"
          % (d[south], np.linalg.norm(V[south] - V[north])))
    assert d[south] == pytest.approx(np.pi * 10.0, rel=0.02)
