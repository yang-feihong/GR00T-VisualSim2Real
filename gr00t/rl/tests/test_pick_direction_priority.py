"""Ordered axis policy, including conflicting width/shape rules."""
import pytest
import torch

from gr00t.rl.pick.grasp_rules import placement_profile, grasp_orientation
from gr00t.rl.robot_control.motion_math import _euler_xyz_quat
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.tests.test_pick_grasp_rules import boxes


@pytest.mark.parametrize('planar', [False, True])
def test_axis_priority_and_selected_reference(planar):
    # Unique long wins over elongation; unique short wins over broad faces;
    # elongation wins over broad faces; only the last shape permits both axes.
    sizes = [[.030, .010, .02], [.090, .060, .02],
             [.051230312, .012467348, .012304059], [.060, .040, .02]]
    points = boxes(sizes, 'cpu')
    identity = points.new_tensor([[1., 0., 0., 0.]]).expand(4, -1)
    profile = placement_profile(points, torch.ones(4, 8, dtype=torch.bool),
                                points.new_zeros(4, 3), identity, points.new_zeros(4),
                                prefer_planar_capture=planar)
    assert profile['direction_sensitive_by_gripper_width'].tolist() == [True, True, False, False]
    assert profile['direction_sensitive_two_axis'].tolist() == [False, False, False, planar]
    assert profile['direction_sensitive'].tolist() == [True, True, True, planar]
    root = points.new_zeros(4, 13)
    root[:, 3] = 1
    # Reference closing direction is near the long axis, opposing short preference.
    state = dict(root_states=root, ee_orn=_euler_xyz_quat(points.new_tensor([[0., .4, .1]]).expand(4,-1)))
    q, _ = grasp_orientation(state, profile, torch.ones(4, dtype=torch.bool))
    close = _quat_rotate(q, points.new_tensor([0., 0., 1.]))
    assert close[0, 0].abs() > .9999  # only long fits, even though elongated
    assert close[1, 1].abs() > .9999  # only short fits
    assert close[2, 1].abs() > .9999  # seed8 must use short, even if long is nearer
    if planar:
        assert close[3, 0].abs() > .9999  # both permitted: nearer long
        state['ee_orn'] = _euler_xyz_quat(points.new_tensor([[-1.4, .4, .1]]).expand(4,-1))
        q, _ = grasp_orientation(state, profile, torch.ones(4, dtype=torch.bool))
        close = _quat_rotate(q, points.new_tensor([0., 0., 1.]))
        assert close[3, 1].abs() > .9999  # nearer short

    # Side approaches use the perpendicular footprint heading for the same
    # admitted face pair; a unique long axis must not retain the short pair.
    state['ee_orn'] = _euler_xyz_quat(points.new_tensor([[-.6, .3, .1]]).expand(4,-1))
    q, _ = grasp_orientation(state, profile, torch.zeros(4, dtype=torch.bool))
    forward = _quat_rotate(q, points.new_tensor([1., 0., 0.]))
    assert forward[0, 1].abs() > .9999
    assert forward[1, 0].abs() > .9999
    assert forward[2, 0].abs() > .9999


def test_seed8_candidate_bank_does_not_reopen_long_axis(monkeypatch):
    from gr00t.rl.pick import pregrasp_search as search
    points = boxes([[.051230312, .012467348, .012304059]], 'cpu')
    mask = torch.ones(1, 8, dtype=torch.bool)
    root = points.new_zeros(1, 13)
    root[:, 3] = 1
    obj = root.clone()
    obj[:, :3] = points.new_tensor([[.6, 0., .5]])
    state = dict(root_states=root, object_state=obj,
                 ee_orn=_euler_xyz_quat(points.new_tensor([[0., .4, .1]])),
                 ee_pos=points.new_zeros(1, 3))
    profile = placement_profile(points, mask, obj[:, :3], obj[:, 3:7], root[:, 2],
                                prefer_planar_capture=True)
    nominal, _ = grasp_orientation(state, profile, torch.ones(1, dtype=torch.bool))
    monkeypatch.setattr(search, 'insertion_start',
                        lambda local, *a, **kw: (local['object_state'][:, :3].clone(), {}))
    _, q, allowed = search.pose_candidates(state, points, mask, root[:, 2], nominal,
                                           profile, None, None, .08)
    # Slots 6/7 are the extra orthogonal face pair (five placements each).
    assert not allowed[:, 30:40].any()
    close = _quat_rotate(q[:, 125], points.new_tensor([0., 0., 1.]))
    assert close[0, 1].abs() > .96  # 15-degree local roll stays near short, not long
