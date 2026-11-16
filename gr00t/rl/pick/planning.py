"""Shared trajectory timing and geometry-derived jaw aperture."""

import math

import torch

from gr00t.rl.robot_control.precision import planning_precision

from gr00t.rl.robot_control.planning_geometry import _slerp
from gr00t.rl.pick.pocket import gripper_pocket_geometry

GRASP_TRANSIT_SPEED_M_S = 0.20
GRASP_CAPTURE_SPEED_M_S = 0.08


@planning_precision
def retime_grasp_approach_batch(
    positions,
    orientations,
    target,
    dt,
    *,
    transit_speed_m_s=GRASP_TRANSIT_SPEED_M_S,
    capture_speed_m_s=GRASP_CAPTURE_SPEED_M_S,
    capacity=4096,
):
    """GPU rest-to-rest paths with independent lengths and terminal padding."""
    if capacity < 2 or positions.ndim != 3 or positions.shape[1] < 2:
        raise ValueError("Retiming requires a capacity and path of at least two points")
    if not all(
        math.isfinite(value) and value > 0 for value in (dt, transit_speed_m_s, capture_speed_m_s)
    ):
        raise ValueError("Retiming timestep and speed limits must be positive")
    if orientations.shape != (*positions.shape[:-1], 4) or target.shape != (len(positions), 3):
        raise ValueError("Retiming pose and target batches must agree")
    distance = (positions[:, 1:] - positions[:, :-1]).norm(dim=-1)
    near = (positions[:, 1:] - target[:, None]).norm(dim=-1) < 0.05
    speed = torch.where(near, capture_speed_m_s, transit_speed_m_s)
    angle = 2 * (orientations[:, 1:] * orientations[:, :-1]).sum(-1).abs().clamp_max(1).acos()
    segment_time = torch.maximum(distance / speed, angle).clamp_min(1e-6)
    timeline = torch.cat((segment_time.new_zeros(len(positions), 1), segment_time.cumsum(-1)), -1)
    lengths = (1.875 * timeline[:, -1] / dt).ceil().long().clamp_min(1) + 1
    valid = (lengths <= capacity) & torch.isfinite(timeline[:, -1])
    lengths = lengths.clamp(2, capacity)
    indices = torch.arange(capacity, device=positions.device)[None]
    t = (indices.to(positions.dtype) / (lengths[:, None] - 1)).clamp_max(1)
    t = t.pow(3) * (10 + t * (-15 + 6 * t))
    times = (timeline[:, -1:] * t).contiguous()
    right = torch.searchsorted(timeline.contiguous(), times, right=True).clamp(
        1, positions.shape[1] - 1
    )
    left = right - 1
    fraction = (times - timeline.gather(1, left)) / segment_time.gather(1, left)
    p0 = positions.gather(1, left[..., None].expand(-1, -1, 3))
    p1 = positions.gather(1, right[..., None].expand(-1, -1, 3))
    q0 = orientations.gather(1, left[..., None].expand(-1, -1, 4))
    q1 = orientations.gather(1, right[..., None].expand(-1, -1, 4))
    p = p0 + fraction[..., None] * (p1 - p0)
    q = _slerp(q0, q1, fraction)
    terminal = indices >= lengths[:, None] - 1
    p = torch.where(terminal[..., None], positions[:, -1:], p)
    q = torch.where(terminal[..., None], orientations[:, -1:], q)
    p[:, 0], q[:, 0] = positions[:, 0], orientations[:, 0]
    return (p, q, lengths), valid


def grasp_aperture_angle(object_size):
    if torch.is_tensor(object_size):
        pocket = gripper_pocket_geometry(str(object_size.device), object_size.dtype)
        radius = object_size[..., :2].amin(-1) / 2
        x = pocket["front_x"] - radius - 0.0015
        z = radius + pocket["fixed_plane_z"]
        return (
            torch.atan2(z, x)
            + ((radius + pocket["moving_plane_offset"]) / torch.hypot(x, z)).clamp_max(0.95).asin()
        )
    pocket = gripper_pocket_geometry()
    radius = min(object_size[:2]) / 2
    center_x = float(pocket["front_x"]) - radius - 0.0015
    center_z = radius + float(pocket["fixed_plane_z"])
    lever_radius = math.hypot(center_x, center_z)
    return math.atan2(center_z, center_x) + math.asin(
        min(0.95, (radius + float(pocket["moving_plane_offset"])) / lever_radius)
    )
