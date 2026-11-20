"""Pure hypothetical arrival/arm states for the shared gap action search."""

import torch

from gr00t.rl.auto_open.pull_entry_gpu import _matrix_quat
from gr00t.rl.robot_control.kinematics import (
    b2z1_gripper_pose_and_jacobian, quaternion_xyzw_to_matrix,
)
from gr00t.rl.robot_control.motion_math import _quat_multiply, _yaw_from_wxyz, _yaw_quat
from gr00t.rl.robot_control.precision import planning_tensor


def predict_gap_state(state, rows, model, body_names, arm_ids, *, xy=None, yaw=None, arm_joints=None):
    """Rebuild FK without mutating live state or borrowing unrelated body poses."""
    result = dict(state)
    for key in ('root_states', 'dof_pos', 'robot_body_state_w', 'ee_pos', 'ee_orn'):
        result[key] = planning_tensor(state[key]).clone()
    root = result['root_states'][rows].clone()
    if xy is not None:
        root[:, :2] = xy.to(root)
    if yaw is not None:
        turn = _yaw_quat(yaw.to(root) - _yaw_from_wxyz(root[:, 3:7]))
        root[:, 3:7] = _quat_multiply(turn, root[:, 3:7])
    root[:, 7:] = 0
    result['root_states'][rows] = root
    if arm_joints is not None:
        result['dof_pos'][rows[:, None], arm_ids[None]] = arm_joints.to(root)
    transforms = model.body_transforms(result['dof_pos'][rows]).to(root)
    order = torch.tensor([model.names.index(name) for name in body_names], device=rows.device)
    transforms = transforms[:, order]
    rotation = quaternion_xyzw_to_matrix(root[:, [4, 5, 6, 3]])
    body_rotation = rotation[:, None] @ transforms[..., :3, :3]
    body_position = (rotation[:, None] @ transforms[..., :3, 3, None]).squeeze(-1) + root[:, None, :3]
    result['robot_body_state_w'][rows, :, :3] = body_position
    result['robot_body_state_w'][rows, :, 3:7] = _matrix_quat(body_rotation)
    ee, orientation, _ = b2z1_gripper_pose_and_jacobian(
        root[:, :3], root[:, [4, 5, 6, 3]], result['dof_pos'][rows][:, arm_ids])
    result['ee_pos'][rows], result['ee_orn'][rows] = ee, _matrix_quat(orientation)
    return result


def gap_arrival_reference(reference, old_roots, new_roots):
    """Move the configured comfort frame with the hypothetical base arrival."""
    origin, quat, offset = (planning_tensor(value).clone() for value in reference)
    origin[:, :2] += new_roots[:, :2] - old_roots[:, :2]
    turn = _yaw_quat(_yaw_from_wxyz(new_roots[:, 3:7]) - _yaw_from_wxyz(old_roots[:, 3:7]))
    return origin, _quat_multiply(turn, quat), offset
