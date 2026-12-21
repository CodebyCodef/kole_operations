"""Mesh I/O: round-trips, guard rails and STL welding.

STL stores loose triangles, so the interesting property is not "did the file
parse" but "is the topology sane after parsing". Every test that loads an STL
checks vertex counts for that reason.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from app.core import mesh_io
from app.core.mesh_io import MeshLoadError, load_mesh, save_mesh
from app.core.model import Mesh


@pytest.fixture()
def sphere_path(tmp_path):
    m = trimesh.creation.icosphere(subdivisions=2, radius=8.0)
    path = tmp_path / "scan.stl"
    m.export(str(path))
    return path


def test_stl_is_welded_on_load(sphere_path):
    """A binary STL has one vertex per triangle corner; loading must weld."""
    mesh = load_mesh(sphere_path)
    assert mesh.n_vertices < 3 * mesh.n_faces
    # icosphere(subdivisions=2) has 162 vertices; welding should land there.
    assert mesh.n_vertices == 162


def test_roundtrip_stl_preserves_geometry(tmp_path):
    m = trimesh.creation.icosphere(subdivisions=1, radius=5.0)
    mesh = Mesh(m.vertices, m.faces)

    path = save_mesh(tmp_path / "out.stl", mesh)
    again = load_mesh(path)

    assert again.n_faces == mesh.n_faces
    assert np.allclose(np.sort(again.V, axis=0), np.sort(mesh.V, axis=0), atol=1e-4)


def test_roundtrip_ply_keeps_vertex_colours(tmp_path):
    m = trimesh.creation.icosphere(subdivisions=1, radius=5.0)
    colours = np.tile(np.array([[10, 200, 30]], np.uint8), (len(m.vertices), 1))
    mesh = Mesh(m.vertices, m.faces, colours)

    path = save_mesh(tmp_path / "out.ply", mesh)
    again = load_mesh(path)

    assert again.colors is not None
    assert np.array_equal(again.colors[0], np.array([10, 200, 30], np.uint8))


def test_ply_colours_follow_the_welded_vertex_count(tmp_path):
    """Welding merges vertices; the colour array must be reindexed with them."""
    m = trimesh.creation.icosphere(subdivisions=1, radius=5.0)
    V = np.asarray(m.vertices)
    F = np.asarray(m.faces)
    V = np.vstack([V, V])
    F = np.vstack([F, F + len(m.vertices)])
    colours = np.vstack([
        np.tile(np.array([[10, 200, 30]], np.uint8), (len(m.vertices), 1)),
        np.tile(np.array([[200, 10, 30]], np.uint8), (len(m.vertices), 1)),
    ])
    soup = trimesh.Trimesh(V, F, process=False)
    soup.visual.vertex_colors = np.hstack(
        [colours, np.full((len(colours), 1), 255, np.uint8)])

    path = tmp_path / "duplicated.ply"
    soup.export(str(path))
    mesh = load_mesh(path)

    assert mesh.n_vertices == len(m.vertices)
    assert mesh.colors is not None
    assert len(mesh.colors) == mesh.n_vertices


def test_missing_file_raises_a_user_facing_error(tmp_path):
    with pytest.raises(MeshLoadError, match="bulunam"):
        load_mesh(tmp_path / "nope.stl")


def test_unsupported_extension_is_rejected(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    with pytest.raises(MeshLoadError, match="Desteklenmeyen"):
        load_mesh(path)


def test_dicom_is_refused_with_an_explanation(tmp_path):
    path = tmp_path / "volume.dcm"
    path.write_bytes(b"\x00" * 128)
    with pytest.raises(MeshLoadError, match="STL veya PLY"):
        load_mesh(path)


def test_oversized_file_is_rejected_before_parsing(monkeypatch, sphere_path):
    monkeypatch.setattr(mesh_io, "MAX_FILE_BYTES", 10)
    with pytest.raises(MeshLoadError, match="büyük"):
        load_mesh(sphere_path)


def test_save_creates_missing_directories(tmp_path):
    mesh = Mesh(np.zeros((3, 3)), np.array([[0, 1, 2]]))
    out = save_mesh(tmp_path / "a" / "b" / "part.stl", mesh)
    assert out.exists()
