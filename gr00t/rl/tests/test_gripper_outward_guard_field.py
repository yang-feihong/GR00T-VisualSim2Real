import itertools
import numpy as np
import pytest
from scipy.spatial import ConvexHull
from gr00t.rl.auto_open.gripper_outward_guard_field import (
    cubes_inside_convex_parts, added_guard_mask, guard_node_values, guard_domain_padding)


def test_signed_guard_bounds_against_exact_box_geometry():
    guard = np.zeros((9, 9, 9), bool); guard[3:6, 3:6, 3:6] = True
    step = .001; values = guard_node_values(guard, step)
    p = np.indices(guard.shape).reshape(3, -1).T*step
    lo, hi = np.full(3, .0025), np.full(3, .0055)
    outside = np.linalg.norm(np.maximum(np.maximum(lo-p, p-hi), 0), axis=1)
    inside = np.minimum(p-lo, hi-p).min(1)
    exact = np.where((p >= lo).all(1)&(p <= hi).all(1), -inside, outside)
    assert np.all(values.ravel() <= .01+exact+2.e-9)


def test_inside_centre_does_not_certify_boundary_straddling_cube():
    box = np.array(list(itertools.product([-.01, .01], repeat=3)))
    points = np.array([[0., 0., 0.], [.0098, 0., 0.], [.011, 0., 0.]])
    assert cubes_inside_convex_parts(points, [box], .0005).tolist() == [True, False, False]


def test_rotated_solid_certificate_covers_all_eight_corners():
    tetra = np.array([[0., 0., 0.], [.03, 0., 0.], [0., .04, 0.], [0., 0., .05]])
    rng = np.random.default_rng(7); points = rng.uniform(-.005, .04, (500, 3))
    half = .0005; good = cubes_inside_convex_parts(points, [tetra], half)
    corners = points[good, None]+np.array(list(itertools.product([-half, half], repeat=3)))
    planes = ConvexHull(tetra).equations
    assert good.any()
    assert np.all(corners@planes[:, :3].T+planes[:, 3] <= 1.e-12)


def test_only_cavity_and_certified_original_solid_cubes_are_removed():
    outer = np.full((3, 3, 3), .005)
    cavity = np.zeros_like(outer, bool); cavity[0] = True
    solid = np.zeros_like(cavity); solid[1, 1, 1] = True
    guard = added_guard_mask(outer, cavity, solid, .001)
    assert not guard[cavity | solid].any()
    assert guard[~(cavity | solid)].all()


def test_thin_finger_contact_is_not_a_second_exterior_distance_requirement():
    # Bottom exterior is 6mm from the intended inner contact. Preserve the
    # outward bottom guard, exclude the original solid, and allow top contact.
    step = .001
    x, y, z = np.meshgrid(np.arange(-.02, .021, step),
                         np.arange(-.02, .021, step),
                         np.arange(-.02, .021, step), indexing='ij')
    outer = np.abs(z+.003)
    solid = (z-step*.5 >= -.003-1.e-12)&(z+step*.5 <= .003+1.e-12)
    cavity = z >= .003-1.e-12
    guard = added_guard_mask(outer, cavity, solid, step)
    values = guard_node_values(guard, step)
    assert values[20, 20, 23]-.0015 > .01
    assert guard[20, 20, 10]  # 7mm outside the bottom still belongs to guard.


def test_empty_added_guard_keeps_existing_far_field_cap():
    values = guard_node_values(np.zeros((3, 3, 3), bool), .001)
    assert np.all(values == np.float32(.03))


def test_far_field_fallback_must_match_expanded_guard_domain():
    guard=np.zeros((51,51,51),bool);guard[25,25,25]=True
    assert guard_domain_padding(guard,.001)==.025
    guard[4,25,25]=True
    with pytest.raises(ValueError,match='below fallback'):
        guard_domain_padding(guard,.001)
