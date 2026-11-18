"""Door/quadruped projection clearance for the selected traversal line."""

import math

import torch

THROUGH_PROJECTION_CLEARANCE_M = 0.10
PUSH_OPEN_ANGLE_RAD = math.radians(85.0)


def push_door_open(gap, angle):
    """Push handoff accepts either projected clearance or 85 degrees."""
    return (gap >= THROUGH_PROJECTION_CLEARANCE_M) | (angle >= PUSH_OPEN_ANGLE_RAD)


def constrain_traversal_line(target_xy, frame_xy, forward, half_width, robot_y_bounds):
    """Limit lateral translation to the centered robot envelope's available frame space."""
    lateral = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    requested = ((target_xy - frame_xy) * lateral).sum(-1)
    room = torch.minimum(
        half_width + robot_y_bounds[:, 0], half_width - robot_y_bounds[:, 1]
    ).clamp_min(0.0)
    effective = requested.clamp(-room, room)
    return target_xy + (effective - requested)[:, None] * lateral, effective


def shared_passage_targets(panel_xy, through_xy, frame_xy, forward, half_width,
                           robot_y_bounds, requested_offset):
    """Apply one frame-limited lateral line to push station and traversal targets."""
    lateral = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    through_xy, effective = constrain_traversal_line(
        through_xy + requested_offset[:, None] * lateral,
        frame_xy, forward, half_width, robot_y_bounds,
    )
    panel_offset = ((panel_xy - frame_xy) * lateral).sum(-1)
    panel_xy = panel_xy + (effective - panel_offset)[:, None] * lateral
    return panel_xy, through_xy, effective


class DoorwayProjection:
    def __init__(self, cosine, sine, robot_lower, robot_upper):
        self.cosine = cosine
        self.sine = sine
        self.robot_lower = robot_lower
        self.robot_upper = robot_upper

    @classmethod
    def from_world(cls, corners, hinge, tangent, hinge_sign, center, forward, robot_y_bounds,
                   lateral_offset=None):
        relative = corners[..., :2] - hinge[:, None, :2]
        cosine = (relative * tangent[:, None, :2]).sum(-1)
        perpendicular = torch.stack((-relative[..., 1], relative[..., 0]), -1)
        sine = (perpendicular * tangent[:, None, :2]).sum(-1) * hinge_sign[:, None]
        left = torch.stack((-forward[:, 1], forward[:, 0]), -1)
        direction = (left * tangent[:, :2]).sum(-1)
        offset = ((center[:, :2] - hinge[:, :2]) * tangent[:, :2]).sum(-1)
        bounds = offset[:, None] + direction[:, None] * robot_y_bounds
        if lateral_offset is not None:
            bounds = bounds + (direction * lateral_offset)[:, None]
        return cls(cosine, sine, bounds.amin(-1), bounds.amax(-1))

    def gap(self, angle, rows):
        """Signed horizontal interval gap; negative means the projections overlap."""
        points = self.cosine[rows] * angle.cos()[:, None] + self.sine[rows] * angle.sin()[:, None]
        return torch.maximum(self.robot_lower[rows] - points.amax(-1),
                             points.amin(-1) - self.robot_upper[rows])

    def passage_offset(self, angle, rows, offset, direction, frame_room, sampling_radius):
        """Reduce random radius 1:1 with clearance lost below the original 10 cm."""
        shift = direction * offset
        centered = DoorwayProjection(
            self.cosine[rows], self.sine[rows],
            self.robot_lower[rows] - shift, self.robot_upper[rows] - shift)
        gap = centered.gap(angle, torch.arange(len(rows), device=rows.device))
        deficit = (THROUGH_PROJECTION_CLEARANCE_M - torch.minimum(gap, frame_room)).clamp_min(0.)
        radius = (sampling_radius - deficit).clamp_min(0.)
        scale = (radius / sampling_radius.clamp_min(1e-8)).clamp_max(1.)
        return offset * scale

    def required_angle(self, *, angle_limit=math.pi):
        """Forecast a planning endpoint; actual handoff must still check the gap."""
        rows = torch.arange(len(self.robot_lower), device=self.cosine.device)
        low = torch.zeros_like(self.robot_lower)
        high = torch.full_like(low, angle_limit)
        for _ in range(24):
            middle = (low + high) * .5
            clear = self.gap(middle, rows) >= THROUGH_PROJECTION_CLEARANCE_M
            high = torch.where(clear, middle, high)
            low = torch.where(clear, low, middle)
        return high
