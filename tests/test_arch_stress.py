"""Detection on a realistic arch: every failure mode that loses a tooth.

A flat four-pad fixture cannot reproduce why a real arch scan misses teeth.
This module builds a full 14-crown height-field arch (molars wide, incisors
narrow, real crown widths) and then switches on one defect at a time:

* coarse scan density -> narrow incisors fall under the vertex floor,
* crowding -> adjacent crowns touch and merge into one oversized component,
* a scan border cutting a molar -> an open crown,
* a gap -> nothing to find there.

Each defect is a regression test for the fix that follows.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.core.tooth_map import detect_teeth

#: real upper-jaw mesiodistal crown widths in mm, right third molar -> left.
#: Incisors are ~5 mm; this is what makes them the teeth a scan loses first.
CROWN_W_MM = (8.5, 9.0, 9.5, 9.5, 6.5, 5.5, 5.0, 5.5, 5.5, 5.0, 6.5, 9.5, 9.5, 9.0)
CROWN_H_MM = (6.5, 6.5, 6.0, 6.0, 7.0, 7.5, 7.5, 7.5, 7.5, 7.0, 6.0, 6.0, 6.5, 6.5)


def _arch(step_mm=0.15, narrow_incisors=True, crowded=False, border_cut=False,
          gap=True, rng=None):
    """A 14-crown upper-jaw height field. Returns (V, F, expected centres)."""
    width = np.asarray(CROWN_W_MM, float)
    if not narrow_incisors:
        width = width * 1.35          # widen everything: not the defect under test

    keep = list(range(14))
    if gap:
        keep.remove(6)                # one side loses a central incisor
    w = width[keep]
    h = np.asarray(CROWN_H_MM, float)[keep]

    t = (np.arange(len(keep)) + 0.5) / len(keep)
    theta = np.pi * (1.0 - t)
    cx = 27.0 * np.cos(theta)
    cy = -40.0 * np.sin(theta) + 38.0
    if crowded:                       # neighbours 6 and 7 pushed into contact
        cx[7] = cx[6] + 0.85 * (w[6] + w[7]) / 2.0

    xs = np.arange(-33.0, 33.0, step_mm)
    ys = np.arange(-6.0, 44.0, step_mm)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.column_stack((xx.ravel(), yy.ravel()))

    # gingiva: a gentle bowl, raised at the arch ends
    z = 0.015 * ((xx.ravel() / 33.0) ** 2 * 9.0 + ((yy.ravel() - 19.0) / 25.0) ** 2 * 4.0)

    # crowns rise out of the gingiva: each cap owns its own concave collar
    # where it meets the gingiva (the sulcus ring the detector reads), and
    # neighbours touch like real teeth do. max(), not sum(): summing makes
    # adjacent crowns one continuous convex ridge with no sulcus between.
    cap = np.full(len(grid), 0.0)
    for (px, py), pw, ph in zip(np.column_stack((cx, cy)), w, h):
        d = np.hypot(grid[:, 0] - px, grid[:, 1] - py)
        # sulcus width ~1 mm: a real crown rises steeply from its sulcus
        cap = np.maximum(cap, ph / (1.0 + np.exp((d - pw / 2.0) / 0.45)))
    z = z + cap

    visible = np.ones(len(grid), bool)
    if border_cut:                    # chop the scan past the last molar
        visible = grid[:, 0] < 25.0

    z = z[visible]
    if rng is not None:               # scanner noise
        z = z + rng.standard_normal(int(visible.sum())) * 0.02

    V = np.column_stack((grid[visible], z))
    nx, ny = len(xs), len(ys)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b, c, d = a + 1, a + nx, a + nx + 1
            if visible[a] and visible[b] and visible[c] and visible[d]:
                faces += ((a, b, d), (a, d, c))
    faces = np.asarray(faces, np.int64)
    # ``visible`` keeps a subset of the grid, so the faces must point into the
    # kept vertices too, not into the grid's full indexing.
    kept = np.flatnonzero(visible)
    remap = np.full(len(grid), -1, np.int64)
    remap[kept] = np.arange(len(kept))
    faces = remap[faces] if faces.size else faces.reshape(0, 3)
    return V, faces, np.column_stack((cx, cy))


def _missed(V, F, expected):
    """(found count, expected indices with no matching crown)."""
    tmap = detect_teeth(V, F)
    got = np.asarray([t.center[:2] for t in tmap]) if len(tmap) else np.zeros((0, 2))
    missed = []
    for i, c in enumerate(expected):
        if len(got) == 0 or np.min(np.hypot(got[:, 0] - c[0], got[:, 1] - c[1])) > 3.0:
            missed.append(i)
    return len(tmap), missed


def test_baseline_arch_detects_every_crown():
    V, F, expected = _arch()
    found, missed = _missed(V, F, expected)
    assert found == 13, f"found {found}, missed {missed}"
    assert missed == []


def test_coarse_scan_keeps_the_narrow_incisors():
    """At 0.25 mm spacing a 5 mm incisor is ~450 vertices: under the fixed
    700-vertex floor the detector used to drop it. Density must not decide
    which teeth exist."""
    V, F, expected = _arch(step_mm=0.25)
    found, missed = _missed(V, F, expected)
    assert found == 13, f"found {found}, missed {missed}"
    assert missed == []


def test_crowded_neighbours_are_split_into_two_crowns():
    V, F, expected = _arch(crowded=True)
    found, missed = _missed(V, F, expected)
    assert found == 13, f"found {found}, missed {missed}"
    assert missed == []


def test_border_cut_molar_is_still_a_crown():
    """A molar half outside the scan is still a tooth: its visible part must
    survive the outline and compactness checks."""
    V, F, expected = _arch(border_cut=True)
    found, missed = _missed(V, F, expected)
    assert found >= 12, f"found {found}, missed {missed}"
    assert not set(missed) - {0}, f"only tooth 0 may be cut by the border, lost {missed}"


def test_noisy_scan_still_separates_crowns():
    V, F, expected = _arch(rng=np.random.default_rng(7))
    found, missed = _missed(V, F, expected)
    assert found == 13, f"found {found}, missed {missed}"
    assert missed == []
