"""Opt-in metadata counterfactual; does not claim exact replay of unrecorded states."""

import math

import torch


def elbow_candidates(roots, initial, target, limits, dt, offsets, roll_step_deg=45):
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz

    from gr00t.rl.envs.door.b2z1_reset_geometry import quaternion_xyzw_to_matrix
    from gr00t.rl.pick import gaze

    batch, count = roots.shape[:2]
    # Joint-space proposals, not a Cartesian product of elbow/shoulder/roll grids.
    index = torch.arange(512, device=roots.device, dtype=roots.dtype)
    unit = (index[:, None] * roots.new_tensor([0.618033989, 0.414213562, 0.732050808])) % 1
    shoulder = (unit[:, 0] * 2 - 1) * math.pi
    elbow = (unit[:, 1] * 2 - 1) * math.pi
    rolls = (unit[:, 2] * 2 - 1) * math.pi
    candidates = len(index)
    body = roots[:, None].expand(-1, candidates, -1, -1).reshape(-1, count, 13)
    joints = initial[:, None, None].expand(-1, candidates, count, -1).clone()
    joints[..., 1] = (joints[..., 1] + shoulder[None, :, None]).clamp(*limits[1])
    joints[..., 3] = (joints[..., 3] + elbow[None, :, None]).clamp(*limits[3])
    p, q, template = gaze.q3_gaze_path(
        body,
        joints.reshape(-1, count, 6),
        target[:, None].expand(-1, candidates, -1).reshape(-1, 3),
        limits,
        dt,
        blend_s=0,
    )
    rotation = quaternion_xyzw_to_matrix(q[..., [1, 2, 3, 0]])
    mount_offset, mount_rotation = gaze.camera_mount_in_ee(p)
    camera, _ = gaze.camera_pose(p, rotation)
    direction = target[:, None, None].expand(-1, candidates, count, -1).reshape(-1, count, 3)
    aimed = gaze.aimed_rotation(rotation @ mount_rotation, direction - camera)
    rotation = quaternion_xyzw_to_matrix(aimed[..., [1, 2, 3, 0]]) @ mount_rotation.T
    p = camera - (rotation @ mount_offset[:, None]).squeeze(-1)
    noise = offsets[:, None].expand(-1, candidates, -1).clone()
    noise[..., 2] += rolls[None]
    p, q = gaze.perturb_camera_aim(
        p,
        _matrix_to_quaternion_wxyz(rotation),
        noise.reshape(-1, 3),
        dt,
    )
    # This probe uses total template travel as ranking cost, not a q2 diagnostic.
    return p, q, template, body, shoulder.abs() + elbow.abs(), rolls
