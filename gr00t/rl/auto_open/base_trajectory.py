"""GPU-batched, speed-bounded planar pose trajectories for locomotion."""

from dataclasses import dataclass

import torch

from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.utils.batch_invariant_math import (
    fixed_norm,
)


@dataclass(frozen=True)
class BaseTrajectoryConfig:
    linear_speed_m_s: float = 0.25
    angular_speed_rad_s: float = 0.40


def wrapped_angle(angle):
    return torch.atan2(angle.sin(), angle.cos())


def approach_retreat_waypoints(start, finish_xy, finish_yaw, wall_normal):
    """Retreat at fixed yaw to the endpoint's wall depth, then translate and turn."""
    retreat = ((finish_xy - start[:, :2]) * wall_normal).sum(-1).clamp_min(0.0)
    retreat_xy = start[:, :2] + retreat[:, None] * wall_normal
    return torch.stack(
        (torch.cat((retreat_xy, start[:, 2:3]), -1),
         torch.cat((finish_xy, finish_yaw[:, None]), -1)),
        dim=1,
    ), retreat > 1.0e-6


def panel_station_waypoints(start, line_origin, forward, finish_xy, finish_yaw):
    """One continuous lateral-then-forward route, with no intermediate acceptance."""
    longitudinal = ((start[:, :2] - line_origin) * forward).sum(-1)
    aligned = line_origin + longitudinal[:, None] * forward
    return torch.stack(
        (torch.cat((aligned, finish_yaw[:, None]), -1),
         torch.cat((finish_xy, finish_yaw[:, None]), -1)),
        dim=1,
    )


def _rotate_xy(offset, yaw):
    c, s = yaw.cos(), yaw.sin()
    return torch.stack(
        (c * offset[..., 0] - s * offset[..., 1], s * offset[..., 0] + c * offset[..., 1]),
        dim=-1,
    )


def frame_traversal_waypoints(
    start, frame_xy, forward, finish, *, body_anchor_xy=None, frame_half_width=None,
):
    """Align and cross on the parallel line selected by the endpoint's lateral offset."""
    lateral = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    line_offset = ((finish[:, :2] - frame_xy) * lateral).sum(-1)
    depth = ((frame_xy - start[:, :2]) * forward).sum(-1)
    alignment_xy = frame_xy + line_offset[:, None] * lateral - depth[:, None] * forward
    heading = torch.atan2(forward[:, 1], forward[:, 0])
    if body_anchor_xy is not None:
        initial_offset = _rotate_xy(body_anchor_xy, start[:, 2])
        aligned_offset = _rotate_xy(body_anchor_xy, heading)
        compensation = ((initial_offset - aligned_offset) * forward).sum(-1)
        alignment_xy = alignment_xy + compensation[:, None] * forward
    progress = ((finish[:, :2] - alignment_xy) * forward).sum(-1).clamp_min(0.0)
    finish = torch.cat((alignment_xy + progress[:, None] * forward, finish[:, 2:3]), -1)
    route = torch.stack(
        (
            torch.cat((alignment_xy, heading[:, None]), -1),
            finish,
        ),
        dim=1,
    )
    if body_anchor_xy is not None and frame_half_width is not None:
        shoulder_start = start[:, :2] + initial_offset
        shoulder_end = alignment_xy + aligned_offset
        start_side = ((shoulder_start - frame_xy) * lateral).sum(-1)
        end_side = ((shoulder_end - frame_xy) * lateral).sum(-1)
        boundary = start_side.clamp(-frame_half_width, frame_half_width)
        distance = end_side - start_side
        fraction = torch.where(
            distance.abs() > 1e-7,
            (boundary - start_side) / torch.where(distance.abs() > 1e-7, distance, 1.0),
            0.0,
        ).clamp(0.0, 1.0)
        shoulder_entry = shoulder_start + fraction[:, None] * (shoulder_end - shoulder_start)
        entry = torch.cat((shoulder_entry - initial_offset, start[:, 2:3]), -1)
        route = torch.cat((entry[:, None], route), dim=1)
    return route


class BasePoseTrajectory:
    """Precompute once; sample on device and hold the exact final pose."""

    def __init__(self, num_envs, device, capacity=4096, config=BaseTrajectoryConfig()):
        self.config = config
        self.capacity = capacity
        self.poses = torch.zeros(num_envs, capacity, 3, device=device)
        self.velocities = torch.zeros_like(self.poses)
        self.length = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.index = torch.zeros_like(self.length)
        self.first_segment_end = torch.zeros_like(self.length)

    def clear(self, rows):
        self.length[rows] = 0
        self.index[rows] = 0
        self.first_segment_end[rows] = 0

    def install(self, rows, start, waypoints, dt, *, body_anchor_xy=None, prefix_segments=1):
        if not len(rows):
            return
        vertices = torch.cat((start[:, None], waypoints), dim=1)
        if body_anchor_xy is not None:
            # Interpolate the selected body anchor; recover trunk XY after yaw interpolation.
            vertices = vertices.clone()
            vertices[..., :2] += _rotate_xy(body_anchor_xy[:, None], vertices[..., 2])
        delta = vertices[:, 1:] - vertices[:, :-1]
        delta[..., 2] = wrapped_angle(delta[..., 2])
        travel = fixed_norm(delta[..., :2])
        if body_anchor_xy is not None:
            # Bound trunk speed too, including translation induced by rotation about the anchor.
            travel = travel + fixed_norm(body_anchor_xy)[:, None] * delta[..., 2].abs()
        duration = torch.maximum(
            travel / self.config.linear_speed_m_s,
            delta[..., 2].abs() / self.config.angular_speed_rad_s,
        )
        steps = torch.ceil(duration / dt).to(torch.int64)
        total = steps.sum(-1)
        if torch.any(total >= self.capacity):
            raise ValueError("base trajectory exceeds sample capacity")
        self.first_segment_end[rows] = steps[:, :prefix_segments].sum(-1)
        times = torch.arange(self.capacity, device=start.device)[None]
        ends = steps.cumsum(-1)
        sample_times = times.expand(len(rows), -1).contiguous()
        segment = torch.searchsorted(ends, sample_times, right=True).clamp_max(
            waypoints.shape[1] - 1
        )
        count = steps.gather(1, segment)
        offset = (ends - steps).gather(1, segment)
        gather = segment[..., None].expand(-1, -1, 3)
        fraction = ((sample_times - offset) / count.clamp_min(1)).clamp(0.0, 1.0)
        poses = vertices[:, :-1].gather(1, gather) + fraction[..., None] * delta.gather(1, gather)
        poses[..., 2] = wrapped_angle(poses[..., 2])
        if body_anchor_xy is not None:
            poses[..., :2] -= _rotate_xy(body_anchor_xy[:, None], poses[..., 2])
        poses = torch.where((times >= total[:, None])[..., None], waypoints[:, -1, None], poses)
        velocity = (poses[:, 1:] - poses[:, :-1]) / dt
        velocity[..., 2] = wrapped_angle(poses[:, 1:, 2] - poses[:, :-1, 2]) / dt
        self.poses[rows] = poses
        self.velocities[rows] = 0.0
        self.velocities[rows, :-1] = velocity
        self.length[rows] = total + 1
        self.index[rows] = 0

    def sample(self, rows, *, advance=None):
        index = self.index[rows]
        pose = self.poses[rows, index]
        velocity = self.velocities[rows, index]
        complete = index >= self.length[rows] - 1
        if advance is None:
            advance = torch.ones_like(index, dtype=torch.bool)
        velocity = torch.where(advance[:, None], velocity, 0.0)
        self.index[rows] = torch.minimum(index + advance.to(torch.int64), self.length[rows] - 1)
        return pose, velocity, complete

    def sample_forward_target(self, rows, target_xy, forward, prefix_steps):
        """Follow a fixed route, limiting its forward ray to a mutable endpoint."""
        index = self.index[rows].clone()
        pose, velocity, _ = self.sample(rows)
        prefix_done = index >= prefix_steps
        excess = ((pose[:, :2] - target_xy) * forward).sum(-1)
        limited = prefix_done & (excess >= 0)
        pose = pose.clone()
        pose[:, :2] -= excess.clamp_min(0)[:, None] * forward * prefix_done[:, None]
        velocity = torch.where(limited[:, None], 0.0, velocity)
        # Only the geometric endpoint can stop reference progression, not tracking error.
        self.index[rows] = torch.where(limited, index, self.index[rows])
        return pose, velocity, prefix_done, limited
