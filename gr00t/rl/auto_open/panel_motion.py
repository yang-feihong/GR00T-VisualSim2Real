"""Shared hinge-speed feedback and geometry for panel manipulation."""

import math
from dataclasses import dataclass

import torch

from gr00t.rl.robot_control.pose_planning import PLANNING_POSITION_TOLERANCE_M

from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.utils.batch_invariant_math import (
    fixed_norm,
)

PUSH_STATION_TIP_CLEARANCE_M = 0.08

PUSH_TIP_MAX_ANGULAR_LEAD_RAD = math.radians(4.0)


def panel_fingertip_reference(target, offsets, depth, normal, standoff):
    """Use the door-facing vertex in the distal 5% as the explicit tip marker."""
    projection = (offsets * depth[..., None, :]).sum(-1)
    distal = projection >= torch.quantile(projection, 0.95, dim=-1, keepdim=True)
    normal_projection = (offsets * normal[..., None, :]).sum(-1)
    index = normal_projection.masked_fill(~distal, torch.inf).argmin(-1)
    tip_offset = offsets.gather(-2, index[..., None, None].expand(*index.shape, 1, 3)).squeeze(-2)
    gap = standoff + (tip_offset * normal).sum(-1) - normal_projection.amin(-1)
    surface = target + tip_offset - gap[..., None] * normal
    return tip_offset, surface


def fingertip_arc_position(surface, tip_offset, hinge, delta):
    """Rotate the tip about the hinge, then recover EE at fixed world attitude."""
    relative = surface - hinge
    c, s = delta.cos(), delta.sin()
    rotated = torch.stack(
        (
            c * relative[..., 0] - s * relative[..., 1],
            s * relative[..., 0] + c * relative[..., 1],
            relative[..., 2].expand_as(c * relative[..., 0]),
        ),
        -1,
    )
    return hinge + rotated - tip_offset


def panel_push_speed_target(hinge, velocity, *, target_speed, kp, max_lead):
    """Use signed proportional lead, retaining retreat above the target speed."""
    lead = (kp * (target_speed - velocity)).clamp(-max_lead, max_lead)
    return hinge + lead


def hinge_speed_target(
    hinge, velocity, integral, *, dt, target_speed, kp, ki, integral_limit, max_lead, start,
    goal=None,
):
    """PI/lead feedback retained for the initial pull pry."""
    error = target_speed - velocity
    integral = (integral + error * dt).clamp(-integral_limit, integral_limit)
    lead = (kp * error + ki * integral).clamp(-max_lead, max_lead)
    target = hinge + lead
    if goal is not None:
        target = torch.minimum(target, goal)
    target = torch.maximum(target, start - math.radians(2.0))
    return target, integral


def outside_comfort_workspace(local_ee, radius):
    return fixed_norm(local_ee[:, :2]) > radius


@dataclass(frozen=True)
class PullPanelConfig:
    insertion_max_horizontal_radius_m: float = 0.60
    insertion_lengths_m: tuple[float, ...] = (0.02, 0.04, 0.06)
    height_nominal_m: float = 1.0
    height_offsets_m: tuple[float, ...] = (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20)
    contact_standoff_m: float = 0.002
    position_tolerance_m: float = PLANNING_POSITION_TOLERANCE_M
    hardware_clearance_m: float = 0.01
    first_entry_radial_clearance_m: float = 0.03
    closed_tip_offset_m: float = 0.101
    closed_half_height_m: float = 0.042
