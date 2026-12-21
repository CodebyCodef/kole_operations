"""Split a design along an adjustable plane into two watertight parts.

The product writes ``PARÇA 1.stl`` / ``PARÇA 2.stl`` and guarantees that each
part is closed, so an open cut is not acceptable: both halves must be capped at
the plane.
"""

from __future__ import annotations

import numpy as np
import trimesh

__all__ = ["plane_frame", "split_mesh"]


def plane_frame(V: np.ndarray, position: float = 0.0,
                angle_deg: float = 0.0, axis: str = "z") -> tuple[np.ndarray, np.ndarray]:
    """Build ``(origin, normal)`` for the cut.

    ``position`` slides the plane along the design's long axis (the axis with
    the largest extent), ``angle_deg`` tilts it. With both at zero the plane
    passes through the centroid and is perpendicular to the long axis, which is
    what the "all zero -> centroid" behaviour in the product does.
    """
    V = np.asarray(V, np.float64)
    centre = V.mean(axis=0)
    extents = V.max(axis=0) - V.min(axis=0)
    long_axis = int(np.argmax(extents))

    normal = np.zeros(3)
    normal[long_axis] = 1.0
    if angle_deg:
        t = np.deg2rad(angle_deg)
        other = (long_axis + 1) % 3
        normal[other] = np.sin(t)
        normal[long_axis] = np.cos(t)
        normal /= np.linalg.norm(normal)

    origin = centre + normal * float(position)
    return origin, normal


def split_mesh(V: np.ndarray, F: np.ndarray, origin: np.ndarray, normal: np.ndarray,
               cap: bool = True) -> tuple[tuple[np.ndarray, np.ndarray],
                                          tuple[np.ndarray, np.ndarray]]:
    """Cut the mesh and return ``((V1, F1), (V2, F2))`` with caps on both sides.

    Part 1 is the side the normal points to. Both parts are closed when the
    input was closed; an input that already had holes keeps them.
    """
    normal = np.asarray(normal, np.float64)
    length = np.linalg.norm(normal)
    if length < 1e-12:
        raise ValueError("plane normal must not be zero")
    normal = normal / length
    origin = np.asarray(origin, np.float64)

    mesh = trimesh.Trimesh(vertices=np.asarray(V, np.float64),
                           faces=np.asarray(F, np.int32), process=False)

    upper = trimesh.intersections.slice_mesh_plane(
        mesh, plane_normal=normal, plane_origin=origin, cap=cap)
    lower = trimesh.intersections.slice_mesh_plane(
        mesh, plane_normal=-normal, plane_origin=origin, cap=cap)

    def parts(m):
        if m is None or len(m.faces) == 0:
            raise ValueError("the cutting plane missed the design")
        return (np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int32))

    return parts(upper), parts(lower)
