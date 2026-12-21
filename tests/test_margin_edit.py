"""Margin editing: control points, whole-line moves and the protected mask.

These tests are pure geometry: no Qt, no viewer. The invariant the carve engine
depends on is that an edited line and the protected mask always describe the
same region, and that every control point stays on the surface.
"""

from __future__ import annotations

import numpy as np
import pytest
import trimesh
from scipy.spatial import cKDTree

from app.core.margin_edit import (MarginEdit, add_control, controls_are_even,
                                  fit_controls, from_tooth, mask_from_curve,
                                  move_control, remove_control, reset, shift,
                                  smooth, undo)
from app.core.tooth_map import Tooth


@pytest.fixture(scope="module")
def sphere():
    m = trimesh.creation.icosphere(subdivisions=4, radius=10.0)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    mask = V[:, 2] > 0.0
    theta = np.linspace(0.0, 2.0 * np.pi, 160, endpoint=False)
    curve = np.column_stack((10 * np.cos(theta), 10 * np.sin(theta),
                             np.zeros_like(theta)))
    tooth = Tooth(index=1, mask=mask, curve=curve,
                  center=np.array([0.0, 0.0, 10.0]))
    return V, F, tooth


def _tree(V):
    return cKDTree(V)


def _on_surface(points, V):
    d = np.linalg.norm(np.atleast_2d(points)[:, None, :] - V[None, :, :],
                       axis=2).min(axis=1)
    return float(d.max())


# ------------------------------------------------------------------ controls
def test_from_tooth_is_even_and_on_the_surface(sphere):
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=8, tree=_tree(V))

    assert len(edit.controls) == 8
    assert controls_are_even(edit.controls, tolerance=0.35)
    assert _on_surface(edit.controls, V) == 0.0
    assert _on_surface(edit.curve, V) == 0.0
    assert len(edit.curve) >= 3


def test_from_tooth_refuses_a_degenerate_curve(sphere):
    V, _, tooth = sphere
    broken = Tooth(index=2, mask=tooth.mask, curve=tooth.curve[:2],
                   center=tooth.center)
    with pytest.raises(ValueError):
        from_tooth(broken, V, count=8)


# --------------------------------------------------------------------- edits
def test_move_control_snaps_to_a_vertex_and_refits(sphere):
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=8, tree=_tree(V))
    # A real edit is local: one handle moves a few tenths of a millimetre.
    target = V[np.argmin(np.linalg.norm(
        V - (edit.controls[0] + np.array([0.0, 0.0, 0.6])), axis=1))]

    moved = move_control(edit, 0, target, V, tree=_tree(V))

    assert np.allclose(moved.controls[0], target)
    assert _on_surface(moved.curve, V) == 0.0
    assert np.array_equal(edit.controls, edit.auto_controls), "the input was mutated"


def test_add_control_inserts_in_cyclic_order_without_deforming(sphere):
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=8, tree=_tree(V))
    position = edit.curve[len(edit.curve) // 3]

    added = add_control(edit, position, V, tree=_tree(V))

    assert len(added.controls) == 9
    assert _on_surface(added.controls, V) == 0.0
    # inserting a point that lies on the existing curve must not move the line
    old_cloud = edit.curve
    new_cloud = added.curve
    dist = np.linalg.norm(old_cloud[:, None, :] - new_cloud[None, :, :], axis=2)
    assert dist.min(axis=1).max() < 0.25


def test_remove_control_refuses_below_three(sphere):
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=3, tree=_tree(V))
    with pytest.raises(ValueError):
        remove_control(edit, 0, V, tree=_tree(V))

    four = from_tooth(tooth, V, count=4, tree=_tree(V))
    assert len(remove_control(four, 0, V, tree=_tree(V)).controls) == 3


def test_shift_moves_the_loop_outward_and_inward(sphere):
    """On this equator loop, outward means away from the north-pole centre,
    i.e. south. The protected north cap grows; the negative shift shrinks it.
    """
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=8, tree=_tree(V))
    start_z = edit.controls[:, 2].mean()

    out = shift(edit, 0.5, V, tree=_tree(V),
                occlusal=tooth.center - edit.controls.mean(axis=0))
    back = shift(out, -0.5, V, tree=_tree(V),
                 occlusal=tooth.center - out.controls.mean(axis=0))

    assert out.controls[:, 2].mean() < start_z - 0.1
    assert back.controls[:, 2].mean() > out.controls[:, 2].mean()
    assert _on_surface(out.controls, V) == 0.0
    assert _on_surface(back.controls, V) == 0.0


def test_smooth_reduces_bending_without_leaving_the_surface(sphere):
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=8, tree=_tree(V))
    rng = np.random.default_rng(0)
    noisy = MarginEdit(
        index=edit.index,
        controls=edit.controls.copy(),
        curve=edit.curve.copy(),
        auto_controls=edit.auto_controls.copy(),
        auto_curve=edit.auto_curve.copy(),
        history=[],
    )
    noisy.controls = noisy.controls + rng.normal(0.0, 0.08, noisy.controls.shape)
    noisy.curve = fit_controls(noisy.controls, V, tree=_tree(V))

    fixed = smooth(noisy, V, iterations=3, tree=_tree(V))

    def bending(points):
        return float(np.linalg.norm(np.diff(points, 2, axis=0)))

    assert bending(fixed.controls) < bending(noisy.controls)
    assert _on_surface(fixed.controls, V) == 0.0


def test_reset_and_undo(sphere):
    V, _, tooth = sphere
    edit = from_tooth(tooth, V, count=8, tree=_tree(V))
    nearby = V[np.argmin(np.linalg.norm(
        V - (edit.controls[0] + np.array([0.0, 0.0, 0.6])), axis=1))]
    moved = move_control(edit, 0, nearby, V, tree=_tree(V))

    assert not np.array_equal(moved.curve, edit.auto_curve)
    assert np.array_equal(reset(moved).curve, edit.auto_curve)
    assert np.array_equal(reset(moved).controls, edit.auto_controls)
    assert np.array_equal(undo(moved).curve, edit.curve)
    assert np.array_equal(undo(moved).controls, edit.controls)
    assert undo(edit).curve is not edit.curve  # a copy, not aliasing


# ----------------------------------------------------------------------- mask
def test_mask_from_equator_is_the_north_cap(sphere):
    V, F, tooth = sphere
    mask = mask_from_curve(V, F, tooth.curve, tooth.center, tree=_tree(V))

    assert mask.any()
    assert mask[np.argmin(np.linalg.norm(V - tooth.center, axis=1))]
    assert mask[V[:, 2] > 3.0].all()
    assert not mask[V[:, 2] < -3.0].any()


def test_mask_follows_an_edited_loop(sphere):
    V, F, tooth = sphere
    edit = shift(from_tooth(tooth, V, count=8, tree=_tree(V)),
                 -2.0, V, tree=_tree(V),
                 occlusal=tooth.center - from_tooth(
                     tooth, V, count=8, tree=_tree(V)).controls.mean(axis=0))
    mask = mask_from_curve(V, F, edit.curve, tooth.center, tree=_tree(V))

    assert mask.any()
    assert mask[V[:, 2] > 9.0].all()
    # A loop pushed inward protects less than the original cap.
    assert mask.sum() < tooth.mask.sum()


def test_degenerate_curve_returns_an_empty_mask(sphere):
    V, F, tooth = sphere
    assert not mask_from_curve(V, F, np.zeros((0, 3)), tooth.center).any()
    assert not mask_from_curve(V, F, np.zeros((2, 3)), tooth.center).any()
