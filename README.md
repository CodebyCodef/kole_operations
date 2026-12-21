# otokole_local

A local-only rebuild of the OtoKole AI margin-opening workflow: no server, no licence gate,
no network. The shipped application does the real carving on its own servers, so the carve
engine here is a fresh implementation, not a copy.

Behaviour reference: `../APP_SPEC.md`. Build plan: `../LOCAL_BUILD_GUIDE.md`.

## Status

Complete: four engines, four UI pages and the application shell. 96 tests pass.

| Layer | Module | Purpose |
|---|---|---|
| core | `app/core/geometry.py` | vertex normals, edge graph, super-source Dijkstra, scalar smoothing |
| core | `app/core/carve.py` | sulcus displacement engine (İnce / Normal / Ekstra pürüzsüz / Aproksimal Koru) |
| core | `app/core/repair.py` | defect report, topology repair, STL welding |
| core | `app/core/split.py` | plane split into two watertight parts |
| core | `app/core/occlusion.py` | ICP jaw alignment + contact detection |
| core | `app/core/mesh_io.py` | STL/PLY/OBJ load and save, weld-on-load, size guard |
| core | `app/core/segmentation.py` | click → local-normal-continuity region grow → margin outline |
| core | `app/core/margin.py` | closed Catmull-Rom curve, resample, snap to surface |
| core | `app/core/naming.py` | `<base>_<aprox><format><depth>[_extra].stl` |
| ui | `app/ui/viewer.py` | `QtInteractor` wrapper, named actors, point picking |
| ui | `app/ui/base.py` | page scaffolding: scrollable panel, viewport, status strip, file loading |
| ui | `app/ui/page_kole.py` | Kole Açma wizard: load → pick → format/depth → carve → save |
| ui | `app/ui/page_repair.py` | STL Tamir: inspect, repair, save |
| ui | `app/ui/page_split.py` | İş Ayır: plane preview, split, save both parts |
| ui | `app/ui/page_occlusion.py` | Kapanış Bulma: align jaws, show contacts, save |
| ui | `app/ui/main_window.py` | shell, four tabs, theme, language |
| app | `app/main.py` | entry point (`python -m app.main`) |
| app | `app/workers.py` | `QThreadPool` wrapper so engines never block the UI |

## Run

```bat
run.bat            :: launches the app
```

`run.bat` activates `.venv` and runs `python -m app.main`. If the venv does not exist yet,
see `../LOCAL_BUILD_GUIDE.md` §3.

## Run the tests

```bat
.venv\Scripts\python.exe -m pytest -q -s
```

Current result: **96 passed**. `pytest.ini` sets `pythonpath = .` and `testpaths = tests`,
so no installation step is needed. The `-s` flag prints the measurements the assertions use
(depths, timings, volumes, fitness), which is more useful than a bare green bar.

The UI test runs headless: `tests/conftest.py` sets `QT_QPA_PLATFORM=offscreen` before Qt is
imported. It covers construction, tab wiring, actor bookkeeping and the result/original toggle;
it does not judge rendering.

## Environment

Python 3.13.5, NumPy 2.5.5, SciPy 1.18.1, trimesh 5.2.2, pymeshlab 2025.7,
PySide6 6.8.3, pyvista 0.49.3, pyvistaqt 0.14.1, VTK 9.7.2.
Full pinned set in `requirements.txt`, with notes on why each non-obvious entry is there.

## Notes that cost time to learn

- `numpy<2` cannot be installed on Python 3.13 — there is no cp313 wheel.
- pymeshlab 2025.7 namespaced every filter: `close_holes` is `meshing_close_holes`.
  `remove_self_intersections` does not exist at all.
- `meshing_close_holes(maxholesize=N)` counts **boundary edges**, not millimetres.
- `trimesh` cap needs `shapely` + `mapbox-earcut` + `networkx`, and only asks for them
  at the moment you cap.
- Smoothing a millimetre-valued displacement field eats ~30% of its peak; smooth the
  unit shape and scale afterwards.
- PySide6 6.12.1 fails on this machine with `ImportError: DLL load failed while importing
  QtCore` (missing procedure). 6.8.3 works. Pin it.
- `QT_API=pyside6` must be set before `qtpy` is imported, or pyvistaqt raises
  `QtBindingsNotFoundError`. `app/config.py` does it with `os.environ.setdefault`.
