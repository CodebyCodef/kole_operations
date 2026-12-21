"""Mesh inspection and repair.

Wraps MeshLab through `pymeshlab`. Filter names were verified against
pymeshlab 2025.7, where every filter gained a namespace prefix -- the names
used by most tutorials (`close_holes`, `repair_non_manifold_edges`) no longer
exist and raise `PyMeshLabFilterError`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pymeshlab

__all__ = ["DefectReport", "inspect_mesh", "repair_mesh", "weld_vertices"]


@dataclass(frozen=True)
class DefectReport:
    """What the checker found. All counts are absolute."""

    boundary_edges: int = 0        # open edges: tears and holes
    holes: int = 0                 # closed boundary loops
    non_manifold_edges: int = 0
    non_manifold_vertices: int = 0
    unreferenced_vertices: int = 0
    is_two_manifold: bool = True
    self_intersections: int = 0    # filled in by `inspect_mesh`

    @property
    def is_clean(self) -> bool:
        return (self.boundary_edges == 0 and self.holes == 0
                and self.non_manifold_edges == 0 and self.self_intersections == 0)

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        if self.is_clean:
            return "Mesh temiz: yırtık / delik / ters yüz yok."
        parts = []
        if self.holes:
            parts.append(f"{self.holes} delik")
        if self.non_manifold_edges:
            parts.append(f"{self.non_manifold_edges} katlı kenar")
        if self.self_intersections:
            parts.append(f"{self.self_intersections} kendini kesen yüz")
        return ", ".join(parts) or f"{self.boundary_edges} açık kenar"


def _meshset(V: np.ndarray, F: np.ndarray) -> pymeshlab.MeshSet:
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(V, np.float64),
                               face_matrix=np.asarray(F, np.int32)))
    return ms


def inspect_mesh(V: np.ndarray, F: np.ndarray,
                 count_self_intersections: bool = True) -> DefectReport:
    """Measure the mesh defects without changing it.

    Self-intersection counting is O(n log n) plus a triangle-pair test and is
    slow on big scans, hence the flag -- the UI exposes it as "yavaş" (slow).
    """
    ms = _meshset(V, F)
    ms.apply_filter("get_topological_measures")
    m = ms.get_topological_measures()

    self_hits = 0
    if count_self_intersections:
        ms.apply_filter("compute_selection_by_self_intersections_per_face")
        self_hits = int(ms.current_mesh().selected_face_number())

    return DefectReport(
        boundary_edges=int(m["boundary_edges"]),
        holes=int(m["number_holes"]),
        non_manifold_edges=int(m["non_two_manifold_edges"]),
        non_manifold_vertices=int(m["non_two_manifold_vertices"]),
        unreferenced_vertices=int(m["unreferenced_vertices"]),
        is_two_manifold=bool(m["is_mesh_two_manifold"]),
        self_intersections=self_hits,
    )


def repair_mesh(V: np.ndarray, F: np.ndarray, *,
                close_large_holes: bool = False,
                fix_self_intersections: bool = False,
                max_hole_edges: int | None = None) -> tuple[np.ndarray, np.ndarray, DefectReport]:
    """Repair topology and return ``(V, F, report_after)``.

    ``maxholesize`` is counted in *boundary edges*, not millimetres, which is
    easy to get wrong: a hemisphere's opening is only 48 edges, so a "safe"
    value of 60 silently caps the whole model. The default therefore stays at
    30 edges -- micro-tears are a handful of edges, while the outer border of a
    real scan is hundreds to thousands and must stay open. ``close_large_holes``
    raises the limit for the explicit "close big holes too" option.

    Self-intersections are detected but not "fixed" -- MeshLab has no filter for
    it. Setting ``fix_self_intersections`` runs an isotropic remesh, which
    resolves most of them at the cost of changing the vertex count.
    """
    ms = _meshset(V, F)

    limit = max_hole_edges if max_hole_edges is not None else (5000 if close_large_holes else 30)

    ms.apply_filter("meshing_repair_non_manifold_edges")
    ms.apply_filter("meshing_remove_duplicate_vertices")
    ms.apply_filter("meshing_remove_duplicate_faces")
    ms.apply_filter("meshing_remove_null_faces")
    ms.apply_filter("meshing_close_holes", maxholesize=limit)
    ms.apply_filter("meshing_re_orient_faces_coherently")
    ms.apply_filter("meshing_remove_unreferenced_vertices")

    if fix_self_intersections:
        ms.apply_filter("meshing_isotropic_explicit_remeshing",
                        iterations=3, adaptive=True)
        ms.apply_filter("meshing_remove_unreferenced_vertices")

    out = ms.current_mesh()
    new_V = np.asarray(out.vertex_matrix(), dtype=np.float64)
    new_F = np.asarray(out.face_matrix(), dtype=np.int32)
    return new_V, new_F, inspect_mesh(new_V, new_F)


def weld_vertices(
    V: np.ndarray,
    F: np.ndarray,
    tolerance: float = 1e-6,
    *,
    return_representatives: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge coincident vertices -- the usual fix for STL unwelding.

    STL stores three loose vertices per triangle, so every scanned STL arrives
    with its topology destroyed. This restores index sharing in linear time.

    ``return_representatives`` additionally returns the original index kept for
    each welded vertex, so callers can reindex per-vertex data (colours,
    normals) with the same merge.
    """
    key = np.round(np.asarray(V, np.float64) / max(tolerance, 1e-12)).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    new_F = inverse[np.asarray(F, np.int64)]
    # drop triangles that collapsed onto a line or point
    keep = (new_F[:, 0] != new_F[:, 1]) & (new_F[:, 1] != new_F[:, 2]) & (new_F[:, 0] != new_F[:, 2])
    welded_V = np.asarray(V, np.float64)[first]
    welded_F = new_F[keep].astype(np.int32)
    if return_representatives:
        return welded_V, welded_F, first
    return welded_V, welded_F
