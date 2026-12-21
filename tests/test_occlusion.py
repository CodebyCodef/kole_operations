"""Tests for jaw alignment and contact detection."""

from __future__ import annotations

import numpy as np
import trimesh

from app.core.occlusion import align_jaws, best_fit_transform, contacts, icp


def rot(axis: str, deg: float) -> np.ndarray:
    t = np.deg2rad(deg)
    c, s = np.cos(t), np.sin(t)
    T = np.eye(4)
    if axis == "x":
        T[1, 1], T[1, 2], T[2, 1], T[2, 2] = c, -s, s, c
    elif axis == "y":
        T[0, 0], T[0, 2], T[2, 0], T[2, 2] = c, s, -s, c
    else:
        T[0, 0], T[0, 1], T[1, 0], T[1, 1] = c, -s, s, c
    return T


def transform(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    return points @ T[:3, :3].T + T[:3, 3]


def ellipsoid(n: int = 4000) -> np.ndarray:
    """Anisotropic blob with an off-axis bump, so no symmetry survives.

    A plain ellipsoid is a trap: ICP can slide onto a symmetric pose and still
    report fitness 1.0 / rmse 0.0 while being completely wrong. Bumping a vertex
    that sits *on* a symmetry axis does not help -- the landmark has to be
    off-axis for the test to be meaningful.
    """
    m = trimesh.creation.icosphere(subdivisions=4, radius=10.0)
    V = np.asarray(m.vertices, dtype=np.float64) * np.array([1.6, 1.0, 0.7])

    landmark = np.array([12.0, 4.0, 3.0])
    d = np.linalg.norm(V - landmark, axis=1)
    cluster = np.argsort(d)[:3]
    V[cluster] += 2.0 * V[cluster] / np.linalg.norm(V[cluster], axis=1, keepdims=True)
    return V


def test_best_fit_recovers_a_known_rigid_transform():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(50, 3))
    T_true = rot("z", 27.0) @ rot("x", -13.0)
    T_true[:3, 3] = [3.0, -2.0, 5.0]

    T = best_fit_transform(src, transform(src, T_true))
    assert np.allclose(T, T_true, atol=1e-9)


def test_icp_recovers_a_small_misalignment():
    V = ellipsoid()
    T_true = rot("z", 4.0)
    T_true[:3, 3] = [1.5, -0.8, 0.4]

    src = transform(V, T_true)               # what the scanner handed us
    init = rot("z", 1.0)                      # rough guess only
    T, fitness, rmse = icp(src, V, init=init, thresholds=(3.0, 1.0, 0.4, 0.2))

    error = np.linalg.norm(transform(src, T) - V, axis=1).max()
    print("\n  fitness=%.3f rmse=%.4f mm max_error=%.4f mm" % (fitness, rmse, error))
    assert fitness > 0.99
    assert error < 0.05


def test_align_jaws_recovers_a_harder_misalignment():
    lower = ellipsoid()
    T_true = rot("y", 12.0) @ rot("x", -25.0) @ rot("z", 70.0)
    T_true[:3, 3] = [6.0, -4.0, 9.0]
    upper = transform(lower, T_true)

    T, fitness, rmse = align_jaws(upper, lower)
    worst = np.linalg.norm(transform(upper, T) - lower, axis=1).max()
    print("\n  align_jaws fitness=%.3f rmse=%.4f worst=%.4f mm" % (fitness, rmse, worst))
    assert fitness > 0.95
    assert worst < 0.05


def test_align_jaws_reports_poor_fitness_for_unrelated_shapes():
    lower = ellipsoid()
    other = lower * np.array([0.55, 1.35, 0.9])
    other[:, 2] += 3.0

    _, fitness, _ = align_jaws(other, lower)
    print("\n  unrelated fitness=%.3f" % fitness)
    assert fitness < 0.9, "mismatched scans must not look like a closure"


def test_contacts_require_proximity_and_opposing_normals():
    # two flat plates 0.02 mm apart, facing each other
    g = np.stack(np.meshgrid(np.linspace(-5, 5, 20), np.linspace(-5, 5, 20)), axis=-1)
    up_v = np.column_stack((g.reshape(-1, 2), np.full(g.reshape(-1, 2).shape[0], 0.02)))
    lo_v = np.column_stack((g.reshape(-1, 2), np.zeros(g.reshape(-1, 2).shape[0])))
    up_n = np.tile([0.0, 0.0, -1.0], (len(up_v), 1))
    lo_n = np.tile([0.0, 0.0, 1.0], (len(lo_v), 1))

    hit, dist = contacts(up_v, up_n, lo_v, lo_n, max_distance=0.05)
    assert hit.all()

    far, _ = contacts(up_v, up_n, lo_v + np.array([0.0, 0.0, -0.5]), lo_n, max_distance=0.05)
    assert not far.any()

    same_dir, _ = contacts(up_v, up_n, lo_v, np.tile([0.0, 0.0, -1.0], (len(lo_v), 1)),
                           max_distance=0.05)
    assert not same_dir.any(), "parallel surfaces are not a contact"
