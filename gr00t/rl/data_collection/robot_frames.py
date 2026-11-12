"""GPU packing of robot state and actually dispatched actions."""
import torch
from .ee_commands import command_height_invariant_poses
from .schema import DEFAULT_EE_RECORDING_MODE, dataset_tool_rotation
from gr00t.rl.robot_control.kinematics import (
    b2z1_gripper_pose_and_jacobian,
    quaternion_xyzw_to_matrix,
)

def _yaw_frame_pose(root, yaw, position, rotation, ee_recording_mode):
    c, s = yaw.cos(), yaw.sin()
    world_to_yaw = torch.stack((c, s, c * 0, -s, c, c * 0, c * 0, c * 0, c * 0 + 1), -1).reshape(
        -1, 3, 3
    )
    translation = root[:, :3].clone()
    translation[:, 2] = 0
    local = torch.bmm(world_to_yaw, (position - translation)[..., None]).squeeze(-1)
    local -= root.new_tensor([0.22, 0.0, 0.7])
    rotation = world_to_yaw @ dataset_tool_rotation(rotation, ee_recording_mode=ee_recording_mode)
    return torch.cat((rotation[:, :, 0], rotation[:, :, 1], local), -1)


def pack_control_frame(
    before,
    after,
    *,
    arm_ids,
    b2_ids,
    gripper_id,
    previous_arm_position=None,
    joint_mode=None,
    dt=0.02,
    ee_recording_mode=DEFAULT_EE_RECORDING_MODE,
):
    """Observe at t[k]; record the action actually dispatched during [k,k+1)."""
    root = before["root_states"]
    root_rotation = quaternion_xyzw_to_matrix(root[:, [4, 5, 6, 3]])
    roll = torch.atan2(root_rotation[:, 2, 1], root_rotation[:, 2, 2])
    pitch = torch.atan2(
        -root_rotation[:, 2, 0], torch.hypot(root_rotation[:, 2, 1], root_rotation[:, 2, 2])
    )
    yaw = torch.atan2(root_rotation[:, 1, 0], root_rotation[:, 0, 0])
    arm_position = before["dof_pos"][:, arm_ids]
    arm_velocity = (
        torch.zeros_like(arm_position)
        if previous_arm_position is None
        else (arm_position - previous_arm_position) / dt
    )
    ee_rotation = quaternion_xyzw_to_matrix(before["ee_orn"][:, [1, 2, 3, 0]])
    actual_pose = _yaw_frame_pose(root, yaw, before["ee_pos"], ee_rotation, ee_recording_mode)
    body_velocity = torch.bmm(root_rotation.transpose(-1, -2), root[:, 7:10, None]).squeeze(-1)
    body_angular = torch.bmm(root_rotation.transpose(-1, -2), root[:, 10:13, None]).squeeze(-1)
    state = torch.cat(
        (
            arm_position,
            arm_velocity,
            before["dof_pos"][:, gripper_id : gripper_id + 1],
            before["dof_pos"][:, b2_ids],
            before["dof_vel"][:, b2_ids],
            torch.stack((roll, pitch, root[:, 2], root[:, 0], root[:, 1], yaw), -1),
            body_velocity,
            body_angular,
            actual_pose,
        ),
        -1,
    )
    target_position, target_rotation, _ = b2z1_gripper_pose_and_jacobian(
        root[:, :3], root[:, [4, 5, 6, 3]], after["arm_position_target"]
    )
    control_pose = _yaw_frame_pose(root, yaw, target_position, target_rotation, ee_recording_mode)
    command_pose = command_height_invariant_poses(
        root, after["ee_goal_cart_world"], after["ee_goal_orn_quat_world"],
        ee_recording_mode=ee_recording_mode,
    )
    flags = root.new_zeros(len(root), 2)
    if joint_mode is not None:
        flags[:, 0] = joint_mode
    action = torch.cat(
        (
            after["base_command"],
            flags,
            command_pose,
            after["gripper_command"].reshape(-1, 1),
            root.new_zeros(len(root), 1),
            control_pose,
        ),
        -1,
    )
    return state, action
