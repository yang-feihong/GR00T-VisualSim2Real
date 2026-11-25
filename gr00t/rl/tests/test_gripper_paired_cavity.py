import numpy as np
from gr00t.rl.auto_open.gripper_paired_cavity import (
    paired_cavity_planes, cavity_membership, carve_added_margin, exterior_support_planes)


def pad(z):
    p = np.array([[0., -.02, z], [.1, -.02, z],
                  [.1, .02, z], [0., .02, z]])
    return p[[[0, 1, 2], [0, 2, 3]]]


def test_pair_exempts_gap_but_not_outer_sides_back_or_tip():
    limits = np.concatenate((exterior_support_planes(pad(0.), moving=False),
                             exterior_support_planes(pad(.05), moving=True)))
    planes = paired_cavity_planes(pad(0.), pad(.05), exterior_planes=limits)
    points = np.array([[.05, 0., .025], [.05, 0., -.005],
                       [.05, 0., .055], [-.005, 0., .025],
                       [.105, 0., .025], [.05, .025, .025]])
    assert cavity_membership(points, planes).tolist() == [True, False, False, False, False, False]


def test_opening_bounds_move_with_both_jaws():
    top = pad(.05); top[..., 2] += top[..., 0]
    limits = np.concatenate((exterior_support_planes(pad(0.), moving=False),
                             exterior_support_planes(top, moving=True)))
    planes = paired_cavity_planes(pad(0.), top, exterior_planes=limits)
    assert cavity_membership(np.array([[.08, 0., .12]]), planes)[0]
    assert not cavity_membership(np.array([[.01, 0., .12]]), planes)[0]


def test_only_added_cells_inside_cavity_can_change():
    base = np.array([True, True, False, False])
    cavity = np.array([True, False, True, False])
    result = carve_added_margin(base, cavity)
    assert result.tolist() == [False, True, False, False]
    assert np.array_equal(result[~cavity], base[~cavity])


def test_opposing_rear_vertices_cannot_exempt_upper_outer_surface():
    # Rear connector reaches above the upper jaw; a naive paired hull bridges
    # across the upper EXTERIOR. Its body-attached limit must retain the margin.
    lower = np.concatenate((pad(0.), pad(.08)*np.array([.1, 1., 1.])))
    upper = pad(.04)
    limits = np.concatenate((exterior_support_planes(lower, moving=False),
                             exterior_support_planes(upper, moving=True)))
    planes = paired_cavity_planes(lower, upper, exterior_planes=limits)
    assert not cavity_membership(np.array([[.03, 0., .041]]), planes)[0]
    assert cavity_membership(np.array([[.03, 0., .02]]), planes)[0]


def test_exterior_planes_follow_rotating_jaw():
    rotation = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
    points = pad(.04)
    planes = exterior_support_planes(points, moving=True, rotation=rotation)
    probe = np.array([[.05, 0., .041]])@rotation.T
    assert not cavity_membership(probe, planes)[0]


def test_physical_gap_rejects_above_upper_and_below_lower():
    from gr00t.rl.auto_open.gripper_paired_cavity import PhysicalJawGap
    gap = PhysicalJawGap(pad(0.), pad(.05))
    p = np.array([[.05, 0., .025], [.05, 0., -.005],
                  [.05, 0., .055], [.05, .03, .025]])
    assert gap.contains(p).tolist() == [True, False, False, False]


def test_physical_gap_rejects_reversed_drive_pocket():
    from gr00t.rl.auto_open.gripper_paired_cavity import PhysicalJawGap
    gap = PhysicalJawGap(pad(.05), pad(0.))
    assert not gap.contains(np.array([[.05, 0., .025]])).any()


def test_open_mouth_can_extend_past_shorter_jaw_only_with_bounded_hull():
    from gr00t.rl.auto_open.gripper_paired_cavity import PhysicalJawGap
    short = pad(.05).copy(); short[..., 0] *= .5
    gap = PhysicalJawGap(pad(0.), short)
    assert gap.contains(np.array([[.08, 0., .01]])).all()
    assert not gap.contains(np.array([[.12, 0., .01]])).any()


def test_lower_drive_does_not_hide_real_gap_above_fixed_floor():
    from gr00t.rl.auto_open.gripper_paired_cavity import PhysicalJawGap
    moving = np.concatenate((pad(-.02), pad(.05)))
    gap = PhysicalJawGap(pad(0.), moving)
    assert gap.contains(np.array([[.05, 0., .025]])).all()
    assert not gap.contains(np.array([[.05, 0., .055]])).any()


def test_rear_drive_pocket_blocked_from_mouth_is_not_cavity():
    from gr00t.rl.auto_open.gripper_paired_cavity import PhysicalJawGap
    wall = np.array([[[.03, -.02, 0.], [.03, .02, 0.], [.03, .02, .1]],
                     [[.03, -.02, 0.], [.03, .02, .1], [.03, -.02, .1]]])
    fixed = np.concatenate((pad(0.), wall))
    gap = PhysicalJawGap(fixed, pad(.1),
                         mouth_segment=np.array([[.09, 0., 0.], [.09, 0., .1]]))
    assert gap.contains(np.array([[.05, 0., .05]])).all()
    assert not gap.contains(np.array([[.02, 0., .05]])).any()


def test_wrapped_inner_back_is_not_rejected_by_vertical_owner():
    from gr00t.rl.auto_open.gripper_paired_cavity import PhysicalJawGap
    # An upper-jaw drive toe is below the point. It must not disqualify air
    # which is directly open to the bounded mouth above that toe.
    moving = np.concatenate((pad(.02), pad(.1)))
    gap = PhysicalJawGap(pad(0.), moving,
                         mouth_segment=np.array([[.09, 0., .02], [.09, 0., .1]]))
    assert gap.contains(np.array([[.05, 0., .05]])).all()


def test_composed_cavity_never_uses_visibility_without_finite_bounds():
    from gr00t.rl.auto_open.gripper_paired_cavity import PairedCavity
    lower, upper = pad(0.), pad(.05)
    limits = np.concatenate((exterior_support_planes(lower, moving=False),
                             exterior_support_planes(upper, moving=True)))
    cavity = PairedCavity(lower, upper, lower, upper, exterior_planes=limits,
                          mouth_segment=np.array([[.1, 0., 0.], [.1, 0., .05]]))
    assert cavity.contains(np.array([[.05, 0., .025]])).all()
    assert not cavity.contains(np.array([[.15, 0., .025], [.05, .03, .025],
                                         [.05, 0., -.01], [.05, 0., .06]])).any()


def test_drive_air_behind_hinge_is_never_clamping_cavity():
    lower = pad(0.).copy(); lower[..., 0] -= .05
    upper = pad(.05).copy(); upper[..., 0] -= .05
    limits = np.concatenate((exterior_support_planes(lower, moving=False),
                             exterior_support_planes(upper, moving=True)))
    planes = paired_cavity_planes(lower, upper, exterior_planes=limits)
    assert not cavity_membership(np.array([[-.02, 0., .025]]), planes)[0]
    assert cavity_membership(np.array([[.02, 0., .025]]), planes)[0]


def test_inner_wall_relabel_uses_complete_skin_not_old_labels():
    from gr00t.rl.auto_open.gripper_paired_cavity import PhysicalJawGap, mouth_visible_inner_faces
    mouth = np.array([[.1, 0., 0.], [.1, 0., .05]])
    lower, upper = pad(0.), pad(.05)[:, ::-1]
    visibility = PhysicalJawGap(lower, upper, mouth_segment=mouth)
    skin = np.concatenate((lower, upper, pad(.06), pad(-.01)[:, ::-1]))
    inner, mixed = mouth_visible_inner_faces(skin, visibility, mouth)
    assert inner.tolist() == [True, True, True, True, False, False, False, False]
    assert not mixed.any()
