"""GPU-batched, speed-bounded planar pose trajectories for locomotion."""

from gr00t.rl.robot_control.base_trajectory import _rotate_xy


import torch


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
