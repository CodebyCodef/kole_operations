"""Static occlusion: align two jaws and find the contact points.

Implemented with NumPy + SciPy only. Open3D would give this in ten lines, but it
drags Dash, Flask, Jupyter and ipywidgets into the dependency tree (verified:
`pip install --dry-run` pulls ~40 extra packages), which roughly doubles the
packaged size for one function. Point-to-point ICP is short enough to own.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

__all__ = ["best_fit_transform", "icp", "align_jaws", "contacts"]


def best_fit_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Rigid transform (4x4) minimising ||T(src) - dst||, Kabsch/Umeyama."""
    src_c = src.mean(axis=0)
    dst_c = dst.mean(axis=0)
    H = (src - src_c).T @ (dst - dst_c)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = dst_c - R @ src_c
    return T


def icp(src: np.ndarray, dst: np.ndarray, init: np.ndarray | None = None,
        thresholds: tuple[float, ...] = (3.0, 1.0, 0.5, 0.25),
        max_iterations: int = 30) -> tuple[np.ndarray, float, float]:
    """Point-to-point ICP with a shrinking correspondence radius.

    Returns ``(transform, fitness, rmse)`` where fitness is the fraction of
    source points that found a correspondence inside the final threshold.
    """
    tree = cKDTree(dst)
    T = np.eye(4) if init is None else np.asarray(init, dtype=np.float64).copy()
    # the initial guess must move the working points too, otherwise the
    # accumulated matrix and the actual point motion diverge and the returned
    # transform is silently wrong by exactly `init`
    pts = src @ T[:3, :3].T + T[:3, 3]
    last_radius = thresholds[-1]
    rmse = np.inf
    fitness = 0.0

    for radius in thresholds:
        for _ in range(max_iterations):
            distances, indices = tree.query(pts, distance_upper_bound=radius)
            hit = np.isfinite(distances)
            if hit.sum() < 3:
                break
            step = best_fit_transform(pts[hit], dst[indices[hit]])
            pts = pts @ step[:3, :3].T + step[:3, 3]
            T = step @ T
            change = np.abs(step[:3, :3] - np.eye(3)).max() + np.abs(step[:3, 3]).max()
            if change < 1e-7:
                break
        distances, _ = tree.query(pts, distance_upper_bound=last_radius)
        hit = np.isfinite(distances)
        fitness = float(hit.mean())
        rmse = float(np.sqrt((distances[hit] ** 2).mean())) if hit.any() else np.inf

    return T, fitness, rmse


def _pca_frame(points: np.ndarray) -> np.ndarray:
    """4x4 transform moving `points` to its principal-axes frame at the origin."""
    centre = points.mean(axis=0)
    centred = points - centre
    _, _, Vt = np.linalg.svd(centred, full_matrices=False)
    R = Vt if np.linalg.det(Vt) > 0 else np.vstack((Vt[0], Vt[1], -Vt[2]))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ centre
    return T


def _flip_candidates() -> list[np.ndarray]:
    """The four proper rotations that resolve PCA axis-sign ambiguity.

    SVD does not tell you which way each principal axis points, so the frame is
    only defined up to a sign flip per axis. Those flips are 180-degree
    rotations, and only four of the eight sign combinations keep det = +1.
    """
    out = []
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            for sz in (1.0, -1.0):
                if sx * sy * sz > 0:
                    T = np.eye(4)
                    T[0, 0], T[1, 1], T[2, 2] = sx, sy, sz
                    out.append(T)
    return out


def align_jaws(upper: np.ndarray, lower: np.ndarray,
               yaw_starts: int = 8,
               sample: int = 20000) -> tuple[np.ndarray, float, float]:
    """Find the rigid transform that brings `upper` into occlusion with `lower`.

    Strategy: PCA gives a stable starting frame but leaves the axis signs and
    one yaw angle unknown, so a small set of seeds is swept and the best ICP
    result wins. The search runs on a subsample and is then refined on the full
    clouds, which keeps 32 candidate runs affordable on a 200k-vertex scan.

    Two scans that do not belong together will still return *some* transform;
    the caller must treat low fitness as "closure not found", not as a result.
    """
    rng = np.random.default_rng(0)
    up_sub = upper if len(upper) <= sample else upper[rng.choice(len(upper), sample, replace=False)]
    lo_sub = lower if len(lower) <= sample else lower[rng.choice(len(lower), sample, replace=False)]

    frame_u = _pca_frame(up_sub)
    frame_l = _pca_frame(lo_sub)
    # upper -> its PCA frame -> lower
    base = np.linalg.inv(frame_l) @ frame_u

    best: tuple[np.ndarray, float, float] | None = None
    for flip in _flip_candidates():
        for k in range(max(1, yaw_starts)):
            theta = 2.0 * np.pi * k / max(1, yaw_starts)
            c, s = np.cos(theta), np.sin(theta)
            yaw = np.eye(4)
            yaw[0, 0], yaw[0, 2], yaw[2, 0], yaw[2, 2] = c, -s, s, c
            T, fitness, rmse = icp(up_sub, lo_sub, init=flip @ yaw @ base)
            if best is None or fitness > best[1] or (fitness == best[1] and rmse < best[2]):
                best = (T, fitness, rmse)

    assert best is not None
    seed = best[0]
    return icp(upper, lower, init=seed)


def contacts(upper_V: np.ndarray, upper_N: np.ndarray,
             lower_V: np.ndarray, lower_N: np.ndarray,
             max_distance: float = 0.05,
             max_normal_angle_deg: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """Mark upper-jaw vertices that touch the lower jaw.

    A contact needs both proximity and opposing normals; without the normal
    test the buccal and lingual walls touch the opposing jaw everywhere the two
    surfaces pass near each other.
    """
    distances, indices = cKDTree(lower_V).query(upper_V)
    cos_limit = np.cos(np.deg2rad(max_normal_angle_deg))
    opposing = np.einsum("ij,ij->i", upper_N, lower_N[indices]) < -cos_limit
    is_contact = (distances < max_distance) & opposing
    return is_contact, distances
