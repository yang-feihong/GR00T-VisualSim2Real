"""Wrist-camera aiming and soft posture preference in one approach solve."""

import json
import math
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

import torch

from gr00t.rl.robot_control.kinematics import (
    b2z1_gripper_pose_and_jacobian,
    quaternion_xyzw_to_matrix,
)
from gr00t.rl.robot_control.motion_math import (
    _euler_xyz_quat,
    _quat_multiply,
    _yaw_from_wxyz,
    _yaw_quat,
)
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

GAZE_TOLERANCE_RAD = math.radians(10)
GAZE_GRADIENT_LIMIT = 2.


@lru_cache(maxsize=1)
def _nominal_camera_config():
    path = (Path(__file__).parents[1] / 'third_party/visual_wholebody_lowlevel/'
            'legged_gym/scripts/rgb_cameras_dataset.json')
    return json.loads(path.read_text())


def camera_extrinsics(config, reference):
    """Convert the configured link06 camera mount to the gripper FK frame."""
    camera = next(c for c in config['cameras'] if c['name'] == 'left_wrist_0_rgb')
    if camera['body_name'] != 'link06':
        raise ValueError('Approach wrist-camera geometry requires a link06 mount')
    # Same link06/stator/gripper-link convention as pick.gaze.camera_mount_in_ee.
    link_to_ee = _euler_xyz_quat(reference.new_tensor([math.pi / 2, 0., 0.]))
    offset = (_quat_rotate(link_to_ee, reference.new_tensor(camera['position']))
              - reference.new_tensor([.1, 0., 0.]))
    rotation = quaternion_xyzw_to_matrix(_quat_multiply(
        link_to_ee, _euler_xyz_quat(reference.new_tensor(camera['rotation']))
    )[[1, 2, 3, 0]])
    return offset, rotation[:, 0]


def approach_gaze_task(env, handle_center, reference):
    """Resolve effective per-environment mounts, including camera-free runs."""
    configs = getattr(env, 'approach_camera_configs', None)
    frames = []
    for row in range(len(reference)):
        config = (configs.get(row) if isinstance(configs, Mapping)
                  else configs[row] if configs is not None else None)
        if config is None or 'cameras' not in config:
            config = _nominal_camera_config()
        frames.append(camera_extrinsics(config, reference))
    return dict(
        gaze_target_world=handle_center.to(reference),
        camera_offset_in_ee=torch.stack([offset for offset, _ in frames]),
        camera_optical_axis_in_ee=torch.stack([axis for _, axis in frames]),
    )


def camera_path(request, owners, base, joints, anchor, *, jacobian=False):
    """Evaluate actual camera centers/axes at jointly moving base/arm samples."""
    roots = request.state['root_states'][owners].to(joints)
    yaw0 = _yaw_from_wxyz(roots[:, 3:7])
    quaternion = _quat_multiply(
        _yaw_quat(base[..., 2] - yaw0[:, None]), roots[:, None, 3:7])
    xyz = torch.cat((base[..., :2] + anchor[:, None].to(base),
                     roots[:, None, 2:3].expand(-1, base.shape[1], -1)), -1)
    position, rotation, derivative = b2z1_gripper_pose_and_jacobian(
        xyz, quaternion[..., [1, 2, 3, 0]], joints)
    offset = request.task['camera_offset_in_ee'][owners].to(joints)
    optical = request.task['camera_optical_axis_in_ee'][owners].to(joints)
    camera = position + (rotation @ offset[:, None, :, None]).squeeze(-1)
    axis = (rotation @ optical[:, None, :, None]).squeeze(-1)
    return (camera, axis, position, derivative) if jacobian else (camera, axis)


def gaze_cost(request, owners, base, joints, anchor):
    camera, axis = camera_path(request, owners, base, joints, anchor)
    direction = request.task['gaze_target_world'][owners, None].to(camera) - camera
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cosine = (axis * direction).sum(-1).clamp(-1, 1)
    # No constraint on optical roll, and no grasp-position target.
    error = (math.cos(GAZE_TOLERANCE_RAD) - cosine).clamp_min(0)
    ramp = torch.linspace(0, 1, base.shape[1], device=base.device, dtype=base.dtype)
    return (error * ramp).sum(-1) / ramp.sum().clamp_min(1) + error[:, -1] * .5


def posture_cost(request, joints):
    """Soft shoulder/forward coordination and a ten-degree joint reserve.

    For this Z1 chain, in the q1 plane the gripper +X is
    [cos(q2+q3+q4)*cos(q5), sin(q5), -sin(q2+q3+q4)*cos(q5)].
    q6 rolls around +X. The common mounting yaw cancels in the comparison.
    A nearly vertical gripper has no reliable horizontal bearing; smoothly
    suppress its bearing cost instead of dividing by a near-zero projection.
    """
    pitch = joints[..., 1:4].sum(-1)
    forward = pitch.cos() * joints[..., 4].cos()
    lateral = joints[..., 4].sin()
    horizontal_sq = forward.square() + lateral.square()
    cosine = forward / horizontal_sq.clamp_min(1e-6).sqrt()
    alignment = (math.cos(math.radians(35)) - cosine).clamp_min(0).square()
    alignment = alignment * (horizontal_sq / .04).clamp_max(1)
    limits = request.env.dof_pos_limits[request.env.arm_joint_ids].to(joints)
    margin = joints.new_tensor(math.radians(10))
    gap = torch.minimum(joints - limits[:, 0], limits[:, 1] - joints)
    reserve = ((margin - gap).clamp_min(0) / margin).square().amax(-1)
    cost = alignment + reserve * .5
    ramp = torch.linspace(0, 1, joints.shape[1], device=joints.device, dtype=joints.dtype)
    return (cost * ramp).sum(-1) / ramp.sum().clamp_min(1) + cost[:, -1] * .5


def seed_gaze(request, owners, base, joints, anchor):
    """Closed-form q3 seed only; no additional numerical optimization."""
    camera, optical, position, derivative = camera_path(
        request, owners, base, joints, anchor, jacobian=True)
    axis = derivative[..., 3:, 2]
    pivot = position + torch.cross(axis, derivative[..., :3, 2], dim=-1)
    radius = camera - pivot
    destination = request.task['gaze_target_world'][owners, None].to(camera) - pivot
    a = (axis * torch.cross(optical, destination, dim=-1)).sum(-1)
    b = (axis * torch.cross(torch.cross(axis, optical, dim=-1), destination, dim=-1)).sum(-1)
    c = (axis * torch.cross(optical, radius, dim=-1)).sum(-1)
    phase = torch.atan2(b, a)
    spread = torch.acos((c / torch.hypot(a, b).clamp_min(1e-8)).clamp(-1, 1))
    delta = torch.stack((phase + spread, phase - spread), -1)
    delta = torch.atan2(delta.sin(), delta.cos())
    limits = request.env.dof_pos_limits[request.env.arm_joint_ids[2]].to(joints)
    candidates, costs = [], []
    for index in range(2):
        candidate = joints.clone()
        candidate[..., 2] = (candidate[..., 2] + delta[..., index]).clamp(limits[0], limits[1])
        candidate[:, 0] = joints[:, 0]
        candidates.append(candidate)
        costs.append(gaze_cost(request, owners, base, candidate, anchor))
    chosen = torch.stack(costs, -1).argmin(-1)
    candidate = torch.stack(candidates, 1)[torch.arange(len(joints), device=joints.device), chosen]
    ramp = torch.linspace(0, 1, base.shape[1], device=base.device, dtype=base.dtype)
    return torch.lerp(joints, candidate, ramp[None, :, None])


def collision_prioritized_gradients(primary, secondary, collision):
    """Project collision-conflicting preference gradients; certification stays authoritative.

    This is a first-order proposal policy, not a safety guarantee after Adam's
    coordinate-wise preconditioning. The existing full sweep accepts the path.
    """
    dot = sum((aim * obstacle).flatten(1).sum(1)
              for aim, obstacle in zip(secondary, collision))
    norm = sum(obstacle.square().flatten(1).sum(1)
               for obstacle in collision).clamp_min(1e-12)
    conflict = (dot / norm).clamp_max(0)
    gradients = []
    for main, aim, obstacle in zip(primary, secondary, collision):
        shape = (-1,) + (1,) * (aim.ndim - 1)
        aim = aim - conflict.reshape(shape) * obstacle
        size = aim.flatten(1).norm(dim=1).clamp_min(1e-9)
        aim = aim * (GAZE_GRADIENT_LIMIT / size).clamp_max(1).reshape(shape)
        gradients.append(main + aim)
    return gradients


def select_certified_gaze(request, owners, accepted, output, *, diagnostics=None):
    """Choose aiming, posture and duration among certified paths."""
    lengths = output['length']
    ticks = (torch.linspace(0, 1, 25, device=owners.device)[None]
             * (lengths[:, None] - 1)).long()
    poses = output['poses'].gather(1, ticks[..., None].expand(-1, -1, 3))
    joints = output['commands'].gather(1, ticks[..., None].expand(-1, -1, 6))
    aim = gaze_cost(request, owners, poses, joints, poses.new_zeros(len(poses), 2))
    duration = (lengths - 1).to(aim) * float(request.env.dt)
    posture = posture_cost(request, joints)
    score = aim + posture * .1 + duration * .002
    rank = aim.new_full((len(request.start),), float('inf'))
    rank.scatter_reduce_(0, owners[accepted], score[accepted], reduce='amin')
    selected = accepted & (score == rank[owners])
    if diagnostics is not None:
        diagnostics.update(
            certified=accepted.cpu().tolist(), selected=selected.cpu().tolist(),
            gaze_cost=aim.cpu().tolist(), posture_cost=posture.cpu().tolist(), length=lengths.cpu().tolist())
    return selected
