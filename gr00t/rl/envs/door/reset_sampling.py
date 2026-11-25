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

def reset_uniform(seeds, width, stream, round_index=0):
    """Stateless integer-hash RNG; no CPU generator or per-environment dispatch."""
    columns = torch.arange(width, device=seeds.device, dtype=torch.int64)
    values = (seeds[:, None] + columns * 104729 + stream + round_index * 15485863) & 0xFFFFFFFF
    for _ in range(3):
        values = ((values ^ (values >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return (values ^ (values >> 16)).to(torch.float64).div_(4294967296.0).float()


def reset_candidate_is_new(roots, yaw, owners, rejected, rejected_valid):
    """Exclude only recorded failed draws, retaining the original RNG order.

    A few ulps cover batching differences in the camera-to-root transform;
    this is draw identity, not a physical clearance or spawn exclusion radius.
    """
    candidate = torch.cat((roots, yaw[:, None]), -1)
    previous = rejected[owners].to(candidate)
    scale = torch.maximum(candidate[:, None].abs(), previous.abs()).clamp_min(1.)
    same = ((candidate[:, None] - previous).abs()
            <= 4 * torch.finfo(candidate.dtype).eps * scale).all(-1)
    return ~(same & rejected_valid[owners]).any(-1)


def camera_candidates(uniform, width, side, offset_xy, height, *, radius=3.0):
    """Uniform radius, polar angle and yaw on the entire current-side half disk."""
    distance = radius * uniform[..., 0]
    angle = math.pi * (uniform[..., 1] - 0.5)
    camera = torch.stack((side * distance * angle.cos(), distance * angle.sin()), -1)
    yaw = 2 * math.pi * uniform[..., 2] - math.pi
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
    count = 64
    local_boxes = geometry.local_boxes(joint_positions)
    result = torch.zeros((len(seeds), 4), device=seeds.device)
    pending = torch.arange(len(seeds), device=seeds.device)
    for round_index in range((max_candidates + count - 1) // count):
        uniform = reset_uniform(seeds[pending], count * 3, 524287, round_index).reshape(-1, count, 3)
        roots, yaw, visible = camera_candidates(uniform, widths[pending], side, offset_xy, height)
        if pose_transform is not None:
            roots, yaw = pose_transform(roots, yaw)
        row, candidate = torch.where(visible)
        safe = geometry.collision_free(roots[row, candidate], yaw[row, candidate], pending[row], local_boxes, obstacles)
        if extra_acceptance is not None and bool(safe.any()):
            accepted = torch.where(safe)[0]
            safe[accepted] &= extra_acceptance(
                roots[row[accepted], candidate[accepted]],
                yaw[row[accepted], candidate[accepted]], pending[row[accepted]],
            )
        valid = torch.zeros_like(visible)
        valid[row, candidate] = safe
        found = valid.any(-1)
        first = valid.to(torch.int64).argmax(-1)
        selected = torch.arange(len(pending), device=seeds.device)
        pose = torch.cat((roots[selected, first], yaw[selected, first, None]), -1)
        result[pending[found]] = pose[found]
        pending = pending[~found]
        if not len(pending):
            return result
    raise NoCollisionFreeDoorReset(f"No collision-free door reset after {max_candidates} candidates for {len(pending)} environments; pending_seeds={seeds[pending].detach().cpu().tolist()}", result, pending)
