"""Wrist branch semantics must survive changing the approached door side."""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from gr00t.rl.auto_open.grasp_orientation import handle_grasp_candidates
from gr00t.rl.robot_control.geometry import _quat_rotate_np
from gr00t.rl.robot_control.planning_geometry import _slerp


def rotation(quat):
    return Rotation.from_quat(np.asarray(quat)[[1, 2, 3, 0]])


@pytest.mark.parametrize('yaw', [0., .71, -1.57, 2.93])
@pytest.mark.parametrize('side', [-1., 1.])
@pytest.mark.parametrize('hinge_side', [-1., 1.])
@pytest.mark.parametrize('asset_axis_sign', [-1., 1.])
def test_wrist_roll_follows_robot_facing_hinge_side(yaw, side, hinge_side, asset_axis_sign):
    normal = side * np.array([np.cos(yaw), np.sin(yaw), 0.])
    forward = -normal
    right = np.cross(forward, [0., 0., 1.])
    handle_axis = asset_axis_sign * np.array([-np.sin(yaw), np.cos(yaw), 0.])
    candidates, selected, _, _ = handle_grasp_candidates(normal, handle_axis, hinge_side * right)
    target = candidates[selected]
    assert selected == int(hinge_side > 0.)
    np.testing.assert_allclose(_quat_rotate_np(target, np.array([1., 0., 0.])), forward, atol=2.e-7)
    # From the robot's neutral wrist (joint axis down), right hinges turn
    # clockwise and left hinges turn counterclockwise looking toward the door.
    down = np.array([0., 0., -1.])
    start = Rotation.from_matrix(np.column_stack((forward, down, np.cross(forward, down))))
    relative = (start.inv() * rotation(target)).as_rotvec()
    np.testing.assert_allclose(relative, [hinge_side * np.pi / 2, 0., 0.], atol=2.e-7)
    # Original positive-X door side retains its historical endpoint.
    if side > 0.:
        original_axis = np.array([np.sin(yaw), -np.cos(yaw), 0.])
        expected_axis = original_axis if selected else -original_axis
        np.testing.assert_allclose(_quat_rotate_np(target, np.array([0., 1., 0.])), expected_axis, atol=2.e-7)


def test_seed1510079_archived_start_now_turns_clockwise():
    start = np.array([.2189656347, -.2140070498, .5798222423, -.7550240159])
    old_target = np.array([.00527083455, -.7070869803, .7070873380, .00527083175])
    # Preserve the archived target's small pitch, rather than replacing the
    # measured orientation with an exactly horizontal synthetic door frame.
    normal = -_quat_rotate_np(old_target, np.array([1., 0., 0.]))
    old_axis = _quat_rotate_np(old_target, np.array([0., 1., 0.]))
    candidates, selected, _, _ = handle_grasp_candidates(normal, old_axis, [-1., 0., 0.])
    assert selected == 1
    target = candidates[selected]
    assert (rotation(old_target).inv() * rotation(target)).magnitude() == pytest.approx(np.pi, abs=2.e-6)
    old_roll = np.degrees((rotation(start).inv() * rotation(old_target)).as_rotvec()[0])
    new_roll = np.degrees((rotation(start).inv() * rotation(target)).as_rotvec()[0])
    assert old_roll == pytest.approx(-93.3287, abs=.001)
    assert new_roll == pytest.approx(71.5393, abs=.001)
    fractions = torch.linspace(0., 1., 101, dtype=torch.float64)
    route = _slerp(torch.tensor(start)[None], torch.tensor(target, dtype=torch.float64)[None], fractions).numpy()
    relative = (rotation(start).inv() * Rotation.from_quat(route[:, [1, 2, 3, 0]])).as_rotvec()
    assert np.all(np.diff(relative[:, 0]) > 0.)
    assert abs(np.dot(route[0], start / np.linalg.norm(start))) == pytest.approx(1.)
    assert abs(np.dot(route[-1], target / np.linalg.norm(target))) == pytest.approx(1.)
