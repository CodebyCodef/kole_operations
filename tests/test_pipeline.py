"""End-to-end pipeline test: the exact call chain the Kole page uses.

``click -> grow_region -> region_outline -> margin curve -> carve_sulcus ->
save_mesh -> load_mesh``. Unit tests cover each stage; this one proves the
stages agree with each other, which is where integration bugs actually live.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from app.core.carve import carve_sulcus
from app.core.margin import resample_closed, snap_to_surface
from app.core.mesh_io import load_mesh, save_mesh
from app.core.model import Mesh
from app.core.naming import output_name
from app.core.segmentation import grow_region, largest_loop, region_outline


@pytest.fixture(scope="module")
def scan():
    """A closed 10 mm sphere standing in for an arch scan patch."""
    m = trimesh.creation.icosphere(subdivisions=5, radius=10.0)
    return Mesh(np.asarray(m.vertices, np.float64),
                np.asarray(m.faces, np.int32))


def test_click_to_saved_preparation(tmp_path, scan):
    click = scan.V[int(np.argmax(scan.V[:, 2]))]

    # 1. the page turns a click into a protected region and a margin curve
    mask = grow_region(scan.V, scan.F, click)
    loop = largest_loop(region_outline(scan.F, mask))
    assert loop is not None and len(loop) >= 8
    curve = snap_to_surface(resample_closed(scan.V[loop], spacing_mm=0.5), scan.V)

    # 2. every curve point is a real vertex, so the carve field is well defined
    from scipy.spatial import cKDTree

    dist, _ = cKDTree(scan.V).query(curve)
    assert dist.max() < 1e-9

    # 3. carve
    V2, h = carve_sulcus(scan.V, scan.F, curve, tooth=mask, depth_mm=0.3)
    assert np.all(np.linalg.norm(V2[mask] - scan.V[mask], axis=1) == 0.0)
    assert 0.24 < h.max() <= 0.3 + 1e-9

    # 4. save under the product's naming rule, then read it back
    out = tmp_path / output_name("tarama.stl", "normal", 0.3, lang="tr")
    save_mesh(out, Mesh(V2, scan.F))
    again = load_mesh(out)

    assert again.n_vertices == len(V2)
    assert again.n_faces == scan.n_faces


def test_carving_two_teeth_sequentially_keeps_both_preps(tmp_path, scan):
    """The page carves tooth after tooth on the same vertex array."""
    north = int(np.argmax(scan.V[:, 2]))
    south = int(np.argmin(scan.V[:, 2]))

    V = scan.V.copy()
    for seed_idx, depth in ((north, 0.3), (south, 0.2)):
        mask = grow_region(scan.V, scan.F, scan.V[seed_idx])
        loop = largest_loop(region_outline(scan.F, mask))
        curve = snap_to_surface(resample_closed(scan.V[loop], 0.5), scan.V)
        V, h = carve_sulcus(V, scan.F, curve, tooth=mask, depth_mm=depth)
        assert h.max() <= depth + 1e-9

    moved = np.linalg.norm(V - scan.V, axis=1)
    assert moved[north] == 0.0 and moved[south] == 0.0
    assert moved.max() <= 0.3 + 1e-9


def test_reloaded_mesh_is_still_carvable(tmp_path, scan):
    """Welding on load must not destroy the topology the next carve needs."""
    path = save_mesh(tmp_path / "roundtrip.stl", scan)
    reloaded = load_mesh(path)

    click = reloaded.V[int(np.argmax(reloaded.V[:, 2]))]
    mask = grow_region(reloaded.V, reloaded.F, click)
    loop = largest_loop(region_outline(reloaded.F, mask))
    assert loop is not None

    curve = snap_to_surface(resample_closed(reloaded.V[loop], 0.5), reloaded.V)
    V2, h = carve_sulcus(reloaded.V, reloaded.F, curve, tooth=mask, depth_mm=0.3)
    assert np.isfinite(V2).all()
    assert h.max() == pytest.approx(0.3, rel=0.05)
