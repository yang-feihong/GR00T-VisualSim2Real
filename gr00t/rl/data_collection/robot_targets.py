"""Batch robot target conversion shared by collection adapters."""
import numpy as np
import torch
from .schema import DEFAULT_EE_RECORDING_MODE, dataset_tool_rotation
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian

def batched_target_height_invariant_poses(
    root_states, arm_targets, *, ee_recording_mode=DEFAULT_EE_RECORDING_MODE,
):
    """Compute the dataset EE targets for a whole environment batch once."""
    roots = np.asarray(root_states, dtype=np.float64)
    arms = np.asarray(arm_targets, dtype=np.float64)
    if roots.ndim != 2 or roots.shape[1] < 7:
        raise ValueError(f"root_states must have shape (N, >=7), got {roots.shape}")
    if arms.shape != (roots.shape[0], 6):
        raise ValueError(
            f"arm_targets must have shape ({roots.shape[0]}, 6), got {arms.shape}"
        )

    root_position = torch.from_numpy(roots[:, :3])
    root_quaternion_xyzw = torch.from_numpy(roots[:, [4, 5, 6, 3]])
    arm = torch.from_numpy(arms)
    position, rotation, _ = b2z1_gripper_pose_and_jacobian(
        root_position, root_quaternion_xyzw, arm
    )
    position = position.numpy()
    rotation = rotation.numpy()

    tool_rotation = dataset_tool_rotation(rotation, ee_recording_mode=ee_recording_mode)
    quaternion = roots[:, 3:7].copy()
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    w, x, y, z = quaternion.T
    yaw = np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )
    cosine = np.cos(yaw)
    sine = np.sin(yaw)
    world_to_yaw = np.zeros((roots.shape[0], 3, 3), dtype=np.float64)
    world_to_yaw[:, 0, 0] = cosine
    world_to_yaw[:, 0, 1] = sine
    world_to_yaw[:, 1, 0] = -sine
    world_to_yaw[:, 1, 1] = cosine
    world_to_yaw[:, 2, 2] = 1.0

    translated = position.copy()
    translated[:, :2] -= roots[:, :2]
    local_position = np.einsum("nij,nj->ni", world_to_yaw, translated)
    local_position -= np.asarray((0.22, 0.0, 0.7), dtype=np.float64)
    local_rotation = world_to_yaw @ tool_rotation
    return np.concatenate(
        (local_rotation[:, :, 0], local_rotation[:, :, 1], local_position), axis=1
    ).astype(np.float32)


from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.utils.batch_invariant_math import (
    fixed_normalize,
)

def _target_height_invariant_poses_gpu(root_states, arm_targets, *, ee_recording_mode="physical"):
    """Dataset poses with GPU FK and frame transforms before serialization."""
    from gr00t.rl.data_collection.schema import dataset_tool_rotation

    roots = root_states.to(dtype=torch.float64)
    position, rotation, _ = b2z1_gripper_pose_and_jacobian(
        roots[:, :3], roots[:, [4, 5, 6, 3]], arm_targets.to(dtype=torch.float64)
    )
    w, x, y, z = fixed_normalize(roots[:, 3:7], eps=1.0e-12).unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cosine, sine = torch.cos(yaw), torch.sin(yaw)
    world_to_yaw = roots.new_zeros((roots.shape[0], 3, 3))
    world_to_yaw[:, 0, 0] = cosine
    world_to_yaw[:, 0, 1] = sine
    world_to_yaw[:, 1, 0] = -sine
    world_to_yaw[:, 1, 1] = cosine
    world_to_yaw[:, 2, 2] = 1.0
    translated = position.clone()
    translated[:, :2] -= roots[:, :2]
    local_position = (world_to_yaw @ translated.unsqueeze(-1)).squeeze(-1)
    local_position -= roots.new_tensor((0.22, 0.0, 0.7))
    local_rotation = world_to_yaw @ dataset_tool_rotation(rotation, ee_recording_mode=ee_recording_mode)
    return torch.cat((local_rotation[:, :, 0], local_rotation[:, :, 1], local_position), dim=1).to(
        dtype=torch.float32
    )
