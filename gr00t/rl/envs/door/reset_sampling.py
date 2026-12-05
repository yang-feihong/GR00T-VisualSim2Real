"""Device-local door reset sampling using the deployed whole-robot colliders."""

from __future__ import annotations

import math

import numpy as np
import torch

from gr00t.rl.robot_control.kinematics import _axis_rotation
from gr00t.rl.robot_control.robot_collision_model import (
    RobotCollisionModel as RobotResetGeometry, collider_boxes as collider_boxes,
)


__all__ = ["RobotResetGeometry", "collider_boxes", "camera_candidates", "reset_uniform",
           "pack_door_reset_obstacles", "sample_door_resets", "MIN_DOOR_RESET_SIDE_DISTANCE_M"]

MIN_DOOR_RESET_SIDE_DISTANCE_M = 0.25


class NoCollisionFreeDoorReset(RuntimeError):
    """Exhaustion retains already accepted rows for batched preparation."""
    def __init__(self, message, poses, pending_rows):
        super().__init__(message)
        self.poses = poses
        self.pending_rows = pending_rows
        self.accepted = torch.ones(len(poses), device=poses.device, dtype=torch.bool)
        self.accepted[pending_rows] = False

from gr00t.rl.robot_control.initialization_sampling import reset_uniform, reset_candidate_is_new


def camera_candidates(uniform, width, side, offset_xy, height, *, radius=3.0):
    """Uniform radius, polar angle and yaw on the entire current-side half disk."""
    angle = math.pi * (uniform[..., 1] - 0.5)
    from gr00t.rl.robot_control.initialization_sampling import sample_radial_positions
    direction=torch.stack((side*angle.cos(),angle.sin()),-1)
    camera=sample_radial_positions(torch.zeros_like(direction),direction,uniform[...,0],0.,radius)
    from gr00t.rl.robot_control.initialization_sampling import sample_yaws
    yaw = sample_yaws(uniform[...,2])
    rotation = _axis_rotation(yaw, 2, uniform.dtype)
    offset = uniform.new_tensor((*offset_xy, 0.0))
    root = torch.cat((camera, torch.full_like(camera[..., :1], height)), -1)
    root -= (rotation @ offset[:, None]).squeeze(-1)

    endpoints = torch.stack((torch.zeros_like(width), -width / 2), -1)[:, None]
    delta_a = endpoints - camera
    endpoints = torch.stack((torch.zeros_like(width), width / 2), -1)[:, None]
    delta_b = endpoints - camera
    bearing_a = torch.atan2(delta_a[..., 1], delta_a[..., 0]) - yaw
    bearing_b = torch.atan2(delta_b[..., 1], delta_b[..., 0]) - yaw
    arc = torch.atan2(torch.sin(bearing_b - bearing_a), torch.cos(bearing_b - bearing_a))
    middle = bearing_a + arc / 2
    middle = torch.atan2(middle.sin(), middle.cos())
    visible = middle.abs() <= math.pi / 3 + arc.abs() / 2
    valid = visible & (side * root[..., 0] >= MIN_DOOR_RESET_SIDE_DISTANCE_M)
    return root, yaw, valid


def pack_door_reset_obstacles(records, device):
    """Upload scene-authoring metadata once, not during candidate planning."""
    count = max(len(parts) for parts, _ in records)
    centers = np.zeros((len(records), count, 3), dtype=np.float32)
    axes = np.broadcast_to(np.eye(3, dtype=np.float32), (len(records), count, 3, 3)).copy()
    half = np.zeros_like(centers)
    widths = []
    for index, (parts, width) in enumerate(records):
        centers[index, :len(parts)] = np.stack([part[1] for part in parts])
        axes[index, :len(parts)] = np.stack([part[2] for part in parts])
        half[index, :len(parts)] = np.stack([part[3] for part in parts])
        widths.append(width)
    return tuple(torch.tensor(value, device=device) for value in (centers, axes, half)), torch.tensor(widths, device=device)


def sample_door_resets(seeds, joint_positions, geometry, obstacles, widths, side, offset_xy, height,
                       *, pose_transform=None, extra_acceptance=None, max_candidates=512):
    """Reject invalid poses without excluding near-wall valid poses in advance."""
    from gr00t.rl.robot_control.initialization_sampling import rejection_sample_poses
    from gr00t.rl.robot_control.initialization_safety import RobotInitializationSafety
    from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
    boxes=BoxSceneCollision(*obstacles) if len(obstacles) else None
    def room_clear(owners,corners,margin):
        return (boxes.clear(owners,corners,margin) if boxes is not None
                else torch.ones(corners.shape[:2],device=corners.device,dtype=torch.bool))
    safety=RobotInitializationSafety.from_model(geometry,joint_positions,room_clear,
        ground_z=joint_positions.new_zeros(len(seeds)),
        nonfoot=geometry.nonfoot)
    def propose(pending,round_index,count):
        uniform=reset_uniform(seeds[pending],count*3,524287,round_index).reshape(-1,count,3)
        roots,yaw,valid=camera_candidates(uniform,widths[pending],side,offset_xy,height)
        if pose_transform is not None:
            roots,yaw=pose_transform(roots,yaw)
        return torch.cat((roots,yaw[...,None]),-1),valid
    def check(owners,columns,poses):
        safe=safety.room_clear(poses[:,:3],poses[:,3],owners)
        if extra_acceptance is not None and bool(safe.any()):
            active=torch.where(safe)[0]
            safe[active] &= extra_acceptance(poses[active,:3],poses[active,3],owners[active])
        return safe
    result,pending=rejection_sample_poses(seeds,propose,check,max_candidates=max_candidates)
    if len(pending):
        raise NoCollisionFreeDoorReset(f"No collision-free door reset after {max_candidates} candidates for {len(pending)} environments; pending_seeds={seeds[pending].detach().cpu().tolist()}",result,pending)
    return result
