"""The single mutable container passed between the UI and the engines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Mesh", "to_polydata"]


@dataclass
class Mesh:
    """Surface mesh in millimetres.

    ``V`` is kept float64 for computation and cast to float32 only when it goes
    to the GPU. ``colors`` is optional per-vertex RGB, 0-255.
    """

    V: np.ndarray
    F: np.ndarray
    colors: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.V = np.ascontiguousarray(self.V, dtype=np.float64)
        self.F = np.ascontiguousarray(self.F, dtype=np.int32)
        if self.colors is not None:
            self.colors = np.ascontiguousarray(self.colors, dtype=np.uint8)

    def copy(self) -> "Mesh":
        return Mesh(self.V.copy(), self.F.copy(),
                    None if self.colors is None else self.colors.copy())

    @property
    def n_vertices(self) -> int:
        return int(len(self.V))

    @property
    def n_faces(self) -> int:
        return int(len(self.F))

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.V.min(axis=0), self.V.max(axis=0)

    def extent(self) -> np.ndarray:
        lo, hi = self.bounds()
        return hi - lo


def to_polydata(V: np.ndarray, F: np.ndarray, scalars: np.ndarray | None = None):
    """Build a pyvista PolyData without importing pyvista at module level.

    pyvista is only needed by the UI, so the core stays importable in a worker
    thread or a test that never touches Qt.
    """
    import pyvista as pv

    faces = np.hstack(
        [np.full((len(F), 1), 3, dtype=np.int64), np.asarray(F, np.int64)]
    ).ravel()
    pd = pv.PolyData(np.asarray(V, dtype=np.float32), faces)
    if scalars is not None:
        pd.point_data["values"] = np.asarray(scalars)
    return pd
