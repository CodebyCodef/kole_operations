"""Mesh loading and saving with the guard rails a file picker needs.

Two things STL gets wrong out of the box, both handled here:

* STL stores three loose vertices per triangle, so the topology is destroyed on
  load. Every STL is welded before it reaches an engine, otherwise "watertight"
  and "hole" mean nothing.
* Bridges and other corrupt scans can be enormous. Size is checked before the
  file is parsed, not after the process has already allocated 8 GB.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import MAX_FACES, MAX_FILE_BYTES
from .model import Mesh
from .repair import weld_vertices

__all__ = ["MeshLoadError", "load_mesh", "save_mesh", "SUPPORTED_EXTENSIONS"]

SUPPORTED_EXTENSIONS = {".stl", ".ply", ".obj", ".dcm"}


class MeshLoadError(RuntimeError):
    """Raised with a message meant to be shown to the user."""


def _check_file(path: Path) -> None:
    if not path.exists():
        raise MeshLoadError(f"Dosya bulunamadı: {path.name}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise MeshLoadError(f"Desteklenmeyen biçim: {path.suffix}")
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise MeshLoadError(
            f"Dosya çok büyük ({size / 1e6:.0f} MB) — olası kötü niyetli dosya, reddedildi"
        )


def load_mesh(path: str | Path, weld: bool = True) -> Mesh:
    """Load STL / PLY / OBJ into a :class:`Mesh`.

    A CBCT volume saved as DICOM is rejected explicitly: it is not a surface
    scan, and silently producing garbage would be worse than an error.
    """
    path = Path(path)
    _check_file(path)
    suffix = path.suffix.lower()

    if suffix == ".dcm":
        raise MeshLoadError(
            "3Shape .dcm okuma bu sürümde yok. Lütfen taramayı STL veya PLY olarak dışa aktarın."
        )

    import trimesh

    try:
        scene = trimesh.load(str(path), force="mesh", process=False)
    except Exception as exc:  # trimesh raises a zoo of exception types
        raise MeshLoadError(f"Dosya okunamadı: {exc}") from exc

    if not hasattr(scene, "vertices") or len(scene.vertices) == 0:
        raise MeshLoadError("Dosyada yüzey ağı bulunamadı (DICOM hacmi olabilir).")

    if len(scene.faces) > MAX_FACES:
        raise MeshLoadError(
            f"Mesh çok büyük ({len(scene.faces):,} üçgen) — reddedildi"
        )

    V = np.asarray(scene.vertices, dtype=np.float64)
    F = np.asarray(scene.faces, dtype=np.int32)
    loaded_vertices = len(V)

    colors = None
    visual = getattr(scene, "visual", None)
    if visual is not None and getattr(visual, "vertex_colors", None) is not None:
        colors = np.asarray(visual.vertex_colors, dtype=np.uint8)[:, :3]
        if len(colors) != loaded_vertices:
            colors = None

    if weld:
        V, F, representatives = weld_vertices(V, F, return_representatives=True)
        if colors is not None:
            # Welding merges vertices, so per-vertex colours must be merged
            # with the same mapping or they no longer line up with V.
            colors = colors[representatives]

    if len(F) == 0:
        raise MeshLoadError("Dosyada geçerli üçgen kalmadı.")

    return Mesh(V, F, colors)


def save_mesh(path: str | Path, mesh: Mesh) -> Path:
    """Write STL / PLY / OBJ. Creates parent directories."""
    import trimesh

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    out = trimesh.Trimesh(vertices=mesh.V, faces=mesh.F, process=False)
    if mesh.colors is not None and path.suffix.lower() != ".stl":
        alpha = np.full((len(mesh.colors), 1), 255, np.uint8)
        out.visual.vertex_colors = np.hstack([mesh.colors, alpha])

    out.export(str(path))
    return path
