"""Probe: does the VTK rasterisation give a height-field surface, and does a
radius-by-erosion margin circle separate crowns from gingiva?"""

import sys
import time

sys.path.insert(0, "tests")
sys.path.insert(0, ".")

import numpy as np
import pyvista as pv
import vtkmodules.all as vtk
from scipy import ndimage

from test_arch_stress import _arch
from app.core.tooth_map import _occlusal_axis, _height_along
from app.core.geometry import vertex_normals


def voxelise(V, F, cell=0.5):
    up = _occlusal_axis(vertex_normals(V, F))
    up = up / np.linalg.norm(up)
    coords = V @ up
    lo = coords.min()
    origin = (V.min(0) @ up) - 2 * cell
    lo3 = V.min(0) @ up
    dims = np.ceil((coords.max() - lo3) / cell).astype(int) + 4
    dims = np.atleast_1d(np.asarray(dims, np.int64)).reshape(-1)
    if dims.size != 3:
        raise RuntimeError(f"dims {dims!r} from coords {coords.shape}")
    # frame: u, v in plane, z along up
    d = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(up, d); u /= np.linalg.norm(u)
    v = np.cross(up, u)
    xyz = np.column_stack((V @ u, V @ v, coords))
    xyz -= xyz.min(0) - cell
    faces = np.hstack((np.full((len(F), 1), 3), F)).ravel()
    poly = pv.PolyData(xyz, faces.astype(np.int64))
    probe = vtk.vtkImageData()
    probe.SetDimensions(int(dims[0]), int(dims[1]), int(dims[2]))
    probe.SetSpacing(cell, cell, cell)
    probe.AllocateScalars(vtk.VTK_FLOAT, 1)
    probe.GetPointData().GetScalars().Fill(1.0)
    st = vtk.vtkPolyDataToImageStencil()
    st.SetInputData(0, poly)
    st.SetOutputWholeExtent(0, int(dims[0]) - 1, 0, int(dims[1]) - 1, 0, int(dims[2]) - 1)
    st.Update()
    res = vtk.vtkImageStencil()
    res.SetInputData(probe)
    res.SetStencilConnection(st.GetOutputPort())
    res.SetBackgroundValue(0.0)
    res.Update()
    arr = np.asarray(res.GetOutput().GetPointData().GetScalars(), np.float64)
    surf = (arr > 0.5).reshape(int(dims[2]), int(dims[1]), int(dims[0]))
    idx = np.floor(xyz[:, :2] / cell).astype(int)
    z_idx = np.floor(xyz[:, 2] / cell).astype(int)
    return surf, idx, z_idx, xyz, cell


V, F, expected = _arch()
print("V", V.shape, "F", F.shape, "expected", expected.shape)
t = time.time()
surf, idx, z_idx, xyz, cell = voxelise(V, F)
print("voxelise", round(time.time() - t, 2), "s; dims", surf.shape, "surface cells", surf.sum(), "verts", len(V))

# does the surface layer sit at the vertex z index?
hit = surf[z_idx, idx[:, 1], idx[:, 0]]
print("vertex cell occupied:", hit.mean().round(3))
for dz in (-2, -1, 0, 1, 2):
    zz = np.clip(z_idx + dz, 0, surf.shape[0] - 1)
    print(f"  dz={dz}: occupied {surf[zz, idx[:,1], idx[:,0]].mean():.3f}")

# ground = topmost solid per column
top = np.zeros((surf.shape[1], surf.shape[2]), int)
top[:] = -1
for k in range(surf.shape[0]):
    top = np.where(surf[k], k, top)
ok = top >= 0
# height above the lowest ground
zexpr = top.astype(float) * cell
low = np.percentile(zexpr[ok], 5)
H = zexpr - low
H[~ok] = -np.inf

# per vertex: the ground height at its column vs vertices near each crown centre
hei = H[idx[:, 1], idx[:, 0]]
for i, c in enumerate(expected[:14]):
    near = np.hypot(xyz[:, 0] - (c[0] - xyz[:, 0].min() + cell), xyz[:, 1] - (c[1] - xyz[:, 1].min() + cell)) < 1.5
    if near.any():
        print(f"tooth {i:2d}: ground height avg {np.nanmean(H[near][H[near] > -1e8]):.2f}")
