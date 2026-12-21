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
BASE_FACING_WEIGHT = .1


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


def shoulder_target(request, owners, base, anchor):
    """Handle bearing in the mounted q1 frame, with root roll/pitch retained."""
    from gr00t.rl.utils.b2z1_asset import read_arm_mount
    roots=request.state['root_states'][owners].to(base)
    yaw0=_yaw_from_wxyz(roots[:,3:7])
    quaternion=_quat_multiply(_yaw_quat(base[...,2]-yaw0[:,None]),roots[:,None,3:7])
    rotation=quaternion_xyzw_to_matrix(quaternion[..., [1,2,3,0]])
    xyz=torch.cat((base[...,:2]+anchor[:,None].to(base),
                   roots[:,None,2:3].expand(-1,base.shape[1],-1)),-1)
    mount,yaw=read_arm_mount()
    shoulder=xyz+(rotation@base.new_tensor(mount)[None,None,:,None]).squeeze(-1)
    direction=request.task['gaze_target_world'][owners,None].to(base)-shoulder
    local=(rotation.transpose(-1,-2)@direction[...,None]).squeeze(-1)
    horizontal=local[...,:2].square().sum(-1)
    # A target on the shoulder axis has no preferred q1 bearing.
    x=torch.where(horizontal>1e-10,local[...,0],torch.ones_like(horizontal))
    y=torch.where(horizontal>1e-10,local[...,1],torch.zeros_like(horizontal))
    angle=torch.atan2(y,x)-yaw
    return torch.atan2(angle.sin(),angle.cos()),(horizontal/.0025).clamp_max(1)


def posture_cost(request, joints, *, owners=None, base=None, anchor=None):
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
    if owners is not None and 'gaze_target_world' in (getattr(request,'task',None) or {}):
        target,weight=shoulder_target(request,owners,base,anchor)
        facing=(math.cos(math.radians(20))-(joints[...,0]-target).cos()).clamp_min(0).square()
        cost=cost+facing*weight
    ramp = torch.linspace(0, 1, joints.shape[1], device=joints.device, dtype=joints.dtype)
    return (cost * ramp).sum(-1) / ramp.sum().clamp_min(1) + cost[:, -1] * .5


def seed_gaze(request, owners, base, joints, anchor):
    """One shoulder-facing seed in the existing bank; no extra IK or solve."""
    original=joints
    joints=joints.clone()
    limits=request.env.dof_pos_limits[request.env.arm_joint_ids].to(joints)
    target,weight=shoulder_target(request,owners,base,anchor)
    joints[...,0]=torch.where(weight>0,target.clamp(limits[0,0],limits[0,1]),joints[...,0])
    # Interior elbow/wrist seed releases a folded, limit-bound configuration.
    # The original seed still competes under the same collision certificate.
    for index in (1,3,4,5):
        fraction=.25 if index==1 else .5
        joints[...,index]=torch.lerp(limits[index,0],limits[index,1],fraction)
    joints[:,0]=original[:,0]
    camera, optical, position, derivative = camera_path(
        request, owners, base, joints, anchor, jacobian=True)
    candidates, costs = [], []
    # Either pitch joint can place the optical axis in the handle plane.
    # Evaluate closed-form seeds, not another iterative optimizer or IK call.
    for joint in (2,3):
        axis=derivative[...,3:,joint]
        pivot=position+torch.cross(axis,derivative[...,:3,joint],dim=-1)
        radius=camera-pivot
        destination=request.task['gaze_target_world'][owners,None].to(camera)-pivot
        a=(axis*torch.cross(optical,destination,dim=-1)).sum(-1)
        b=(axis*torch.cross(torch.cross(axis,optical,dim=-1),destination,dim=-1)).sum(-1)
        c=(axis*torch.cross(optical,radius,dim=-1)).sum(-1)
        phase=torch.atan2(b,a)
        spread=torch.acos((c/torch.hypot(a,b).clamp_min(1e-8)).clamp(-1,1))
        delta=torch.stack((phase+spread,phase-spread),-1)
        delta=torch.atan2(delta.sin(),delta.cos())
        bound=request.env.dof_pos_limits[request.env.arm_joint_ids[joint]].to(joints)
        for index in range(2):
            candidate=joints.clone()
            candidate[...,joint]=(candidate[...,joint]+delta[...,index]).clamp(bound[0]+.001,bound[1]-.001)
            candidate[:,0]=original[:,0]
            candidates.append(candidate)
            costs.append(gaze_cost(request,owners,base,candidate,anchor)
                +.1*posture_cost(request,candidate,owners=owners,base=base,anchor=anchor))
    chosen = torch.stack(costs, -1).argmin(-1)
    candidate = torch.stack(candidates, 1)[torch.arange(len(joints), device=joints.device), chosen]
    ramp = torch.linspace(0, 1, base.shape[1], device=base.device, dtype=base.dtype)
    ramp=ramp.square()*(3-2*ramp)
    return torch.lerp(original, candidate, ramp[None, :, None])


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


def candidate_scores(request, owners, output, *, diagnostics=None):
    """Shared soft ranking before/after full geometry certification."""
    lengths = output['length']
    ticks = (torch.linspace(0, 1, 25, device=owners.device)[None]
             * (lengths[:, None] - 1)).long()
    poses = output['poses'].gather(1, ticks[..., None].expand(-1, -1, 3))
    joints = output['commands'].gather(1, ticks[..., None].expand(-1, -1, 6))
    aim = gaze_cost(request, owners, poses, joints, poses.new_zeros(len(poses), 2))
    duration = (lengths - 1).to(aim) * float(request.env.dt)
    posture = posture_cost(request, joints, owners=owners, base=poses, anchor=poses.new_zeros(len(poses),2))
    facing_yaw = (getattr(request, 'task', None) or {}).get('base_facing_yaw_world')
    if facing_yaw is None:
        facing_angle = aim.new_zeros(len(owners))
    else:
        delta = poses[:, -1, 2] - facing_yaw[owners].to(poses)
        facing_angle = torch.atan2(delta.sin(), delta.cos())
    facing = 1 - facing_angle.cos()
    from .approach_handle_facing import handle_facing_cost,HANDLE_FACING_WEIGHT
    handle=(getattr(request,'task',None)or{}).get('gaze_target_world')
    handle_cost=(handle_facing_cost(poses[:,-1],handle[owners])if handle is not None else aim.new_zeros(len(owners)))
    score = aim + posture * .1 + duration * .002 + BASE_FACING_WEIGHT * facing + HANDLE_FACING_WEIGHT * handle_cost
    if diagnostics is not None:diagnostics['base_handle_facing_cost']=handle_cost.cpu().tolist()
    if hasattr(request, 'goal_clearance_cost'):
        from gr00t.rl.auto_open.approach_clearance import terminal_goal_clearance, CLEARANCE_SCORE_WEIGHT
        clearance, lower = terminal_goal_clearance(request, owners, poses[:, -1])
        score = score + CLEARANCE_SCORE_WEIGHT * clearance.to(score)
        if diagnostics is not None:
            diagnostics.update(goal_clearance_cost=clearance.cpu().tolist(),
                               goal_clearance_lower_m=lower.cpu().tolist())
    if diagnostics is not None:
        diagnostics.update(
            gaze_cost=aim.cpu().tolist(), posture_cost=posture.cpu().tolist(),
            base_facing_error_deg=torch.rad2deg(facing_angle.abs()).cpu().tolist(),
            base_facing_cost=facing.cpu().tolist(), length=lengths.cpu().tolist())
    return score


def select_certified_gaze(request, owners, accepted, output, *, diagnostics=None):
    """Choose the best soft score only among fully certified paths."""
    score=candidate_scores(request,owners,output,diagnostics=diagnostics)
    rank=score.new_full((len(request.start),),float('inf'))
    rank.scatter_reduce_(0,owners[accepted],score[accepted],reduce='amin')
    selected=accepted & (score==rank[owners])
    if diagnostics is not None:
        diagnostics.update(certified=accepted.cpu().tolist(),selected=selected.cpu().tolist())
    return selected
