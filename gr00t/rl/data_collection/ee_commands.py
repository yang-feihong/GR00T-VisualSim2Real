"""Record raw Cartesian commands independently of joint-target FK results."""

import numpy as np

ACTION_SEMANTICS_VERSION = "raw_command_and_fk_v2"
LEGACY_ACTION_SEMANTICS_VERSION = "fk_alias_v1"


def action_semantics_metadata(version):
    if version not in (ACTION_SEMANTICS_VERSION, LEGACY_ACTION_SEMANTICS_VERSION):
        raise ValueError(f"Unsupported action semantics: {version}")
    return {
        "action_semantics_version": version,
        "arm_action_semantics": {
            "action[5:14]": "raw_cartesian_command" if version == ACTION_SEMANTICS_VERSION else "joint_target_fk_alias",
            "action[16:25]": "joint_target_fk",
            "pose_encoding": "rotation_matrix_first_two_columns_then_xyz",
            "reference_state": "pre_step_root",
            "raw_command_quaternion_order": "wxyz",
            "raw_command_frame": "simulation_world",
            "raw_command_sampling": "current_control_step_after_goal_update_before_ik_trunk_conditioning",
            "joint_control_frames": "raw_cartesian_goal_retained_but_not_used_by_ik",
        },
    }


def command_height_invariant_poses(root_states, position_world, quaternion_world_wxyz, *, ee_recording_mode):
    """Convert the recorded raw command; never infer it from joint targets."""
    import torch
    from gr00t.rl.data_collection.auto_open_standard import dataset_tool_rotation
    from gr00t.rl.envs.door.b2z1_reset_geometry import quaternion_xyzw_to_matrix

    roots = root_states.to(torch.float64)
    rotation = quaternion_xyzw_to_matrix(roots[:, [4, 5, 6, 3]])
    yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
    c, s = yaw.cos(), yaw.sin()
    world_to_yaw = torch.stack((c, s, c * 0, -s, c, c * 0, c * 0, c * 0, c * 0 + 1), -1).reshape(-1, 3, 3)
    origin = roots[:, :3].clone()
    origin[:, 2] = 0
    position = (world_to_yaw @ (position_world.to(torch.float64) - origin)[..., None]).squeeze(-1)
    position -= roots.new_tensor((0.22, 0.0, 0.7))
    orientation = quaternion_xyzw_to_matrix(quaternion_world_wxyz.to(torch.float64)[:, [1, 2, 3, 0]])
    orientation = world_to_yaw @ dataset_tool_rotation(orientation, ee_recording_mode=ee_recording_mode)
    return torch.cat((orientation[:, :, 0], orientation[:, :, 1], position), -1).to(root_states.dtype)


def action_audit_reasons(action, audit, version, *, ee_recording_mode="physical"):
    """New recordings require independent A/B evidence; old recordings stay old."""
    action_semantics_metadata(version)
    if version == LEGACY_ACTION_SEMANTICS_VERSION:
        return [] if np.array_equal(action[:, 5:14], action[:, 16:25]) else ["control_ee_alias_mismatch"]
    reasons = []
    for name in ("ee_goal_cart_world", "ee_goal_orn_quat_world", "arm_joint_target_dispatched", "arm_cartesian_command_active"):
        if name not in audit:
            reasons.append(f"missing_raw_command_audit:{name}")
    for name, block in (("ee_command_height_invariant", slice(5, 14)), ("ee_control_height_invariant", slice(16, 25))):
        if name not in audit:
            reasons.append(f"missing_raw_command_audit:{name}")
        else:
            values = np.asarray(audit[name], dtype=np.float32)
            if values.shape != action[:, block].shape or not np.allclose(values, action[:, block], rtol=0, atol=1e-6):
                reasons.append(f"training_action_raw_audit_mismatch:{name}")
    for name, width in (("ee_goal_cart_world", 3), ("ee_goal_orn_quat_world", 4)):
        if name in audit:
            values = np.asarray(audit[name])
            if values.shape != (len(action), width) or not np.isfinite(values).all():
                reasons.append(f"invalid_raw_command_audit:{name}")
            elif width == 4 and not np.allclose(np.linalg.norm(values, axis=-1), 1, atol=1e-4, rtol=0):
                reasons.append("invalid_raw_command_quaternion")
    if not reasons:
        import torch

        roots = np.zeros((len(action), 13), dtype=np.float64)
        for name in ("root_position_world", "root_quaternion_xyzw"):
            if name not in audit:
                return [f"missing_raw_command_audit:{name}"]
        roots[:, :3] = np.asarray(audit["root_position_world"])
        roots[:, 3:7] = np.asarray(audit["root_quaternion_xyzw"])[:, [3, 0, 1, 2]]
        expected = command_height_invariant_poses(
            torch.from_numpy(roots), torch.as_tensor(np.asarray(audit["ee_goal_cart_world"])),
            torch.as_tensor(np.asarray(audit["ee_goal_orn_quat_world"])),
            ee_recording_mode=ee_recording_mode,
        ).numpy().astype(np.float32)
        if not np.allclose(action[:, 5:14], expected, rtol=0, atol=1e-6):
            reasons.append("raw_command_pose_does_not_match_action_a")
        active = np.asarray(audit["arm_cartesian_command_active"], dtype=bool)
        if active.shape != (len(action),) or not np.array_equal(active, ~action[:, 3:5].astype(bool).any(axis=-1)):
            reasons.append("cartesian_command_mode_mismatch")
    return reasons
