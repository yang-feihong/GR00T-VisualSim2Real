"""Placement-owned side/top rules and analytic external grasp orientations."""

from functools import lru_cache
from pathlib import Path

import torch

from gr00t.rl.auto_open.motion_math import _euler_xyz_quat, _quat_multiply
from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.pick.grasp_size import GRASP_WIDTH_MAX_M, GRASP_WIDTH_MIN_M
from gr00t.rl.pick.tensor_rows import pad_device_rows


@lru_cache(maxsize=512)
def _rule_hull(path):
    import numpy as np

    return np.load(Path(path).with_name("collision_support.npy"))


def asset_rule_support(assets, device):
    """Read immutable, already-baked collision hulls at scene preparation only."""
    rows = []
    for asset in assets:
        if asset.get("usd_path"):
            points = torch.as_tensor(
                _rule_hull(asset["usd_path"]),
                device=device,
                dtype=torch.float32,
            )
        else:
            points = torch.tensor(
                [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)],
                device=device,
            ) * torch.tensor(asset["size_m"], device=device)
        rows.append(points)
    return pad_device_rows(rows)


def mode_rules(object_height, top_height):
    """All heights are in metres above the scene's ground plane."""
    side = (object_height >= 0.03 - 1e-7) & (top_height >= 0.40 - 1e-7)
    top = top_height <= 0.60 + 1e-7
    return {
        "side_allowed": side,
        "top_allowed": top,
        "mode_available": side | top,
        "preferred_mode": torch.where(top, 0, torch.where(side, 1, -1)),
    }


def wrist_tilt_bank(reference):
    """The shared straight/5/10/15/20deg bank, with16 tilt directions per level."""
    tilt = torch.cat(
        (reference.new_zeros(1), reference.new_tensor([5, 10, 15, 20]).repeat_interleave(16))
    )
    azimuth = torch.cat(
        (
            reference.new_zeros(1),
            torch.arange(16, device=reference.device, dtype=reference.dtype).repeat(4)
            * (2 * torch.pi / 16),
        )
    )
    half = tilt * (torch.pi / 360)
    delta = torch.stack(
        (half.cos(), half * 0, half.sin() * azimuth.cos(), half.sin() * azimuth.sin()), -1
    )
    return delta, tilt


def placement_profile(points, mask, object_position, object_orientation, ground_z):
    """Principal axes of the actual XY projection, not the world-aligned bounding box."""
    world = _quat_rotate(object_orientation[:, None], torch.where(mask[..., None], points, 0))
    count = mask.sum(-1).clamp_min(1)
    mean = (world[..., :2] * mask[..., None]).sum(1) / count[:, None]
    centered = (world[..., :2] - mean[:, None]) * mask[..., None]
    xx = centered[..., 0].square().sum(-1)
    yy = centered[..., 1].square().sum(-1)
    xy = (centered[..., 0] * centered[..., 1]).sum(-1)
    angle = 0.5 * torch.atan2(2 * xy, xx - yy)
    long_axis = torch.stack((angle.cos(), angle.sin()), -1)
    short_axis = torch.stack((-angle.sin(), angle.cos()), -1)

    def span(axis):
        values = (world[..., :2] * axis[:, None]).sum(-1)
        return values.masked_fill(~mask, -torch.inf).amax(-1) - values.masked_fill(
            ~mask, torch.inf
        ).amin(-1)

    along, across = span(long_axis), span(short_axis)
    swap = across > along
    long_axis = torch.where(swap[:, None], short_axis, long_axis)
    long_size, short_size = torch.maximum(along, across), torch.minimum(along, across)
    bottom = world[..., 2].masked_fill(~mask, torch.inf).amin(-1)
    top = world[..., 2].masked_fill(~mask, -torch.inf).amax(-1)
    height = top - bottom
    absolute_top = object_position[:, 2] + top - ground_z
    ratio = long_size / short_size.clamp_min(1e-8)
    minimum_width, maximum_width = points.new_tensor(
        [GRASP_WIDTH_MIN_M, GRASP_WIDTH_MAX_M]
    ).unbind()
    long_fits = (long_size >= minimum_width - 1e-6) & (long_size <= maximum_width + 1e-6)
    short_fits = (short_size >= minimum_width - 1e-6) & (short_size <= maximum_width + 1e-6)
    only_one_axis_fits = long_fits ^ short_fits
    return {
        "direction_sensitive": (long_size + 1e-6 >= 2 * short_size) | only_one_axis_fits,
        "direction_sensitive_by_gripper_width": only_one_axis_fits,
        "top_long_axis_graspable_size": long_fits,
        "top_short_axis_graspable_size": short_fits,
        "gripper_capture_width_min_m": minimum_width.expand_as(long_size),
        "gripper_capture_width_max_m": maximum_width.expand_as(long_size),
        "top_long_axis_world_xy": long_axis,
        "top_short_axis_world_xy": torch.stack((-long_axis[:, 1], long_axis[:, 0]), -1),
        "top_long_m": long_size,
        "top_short_m": short_size,
        "top_axis_ratio": ratio,
        "object_height_m": height,
        "object_top_above_ground_m": absolute_top,
        **mode_rules(height, absolute_top),
    }


def grasp_orientation(state, profile, top):
    """Pitch from measured entry EE; add only placement-permitted yaw or roll."""
    reference = state["ee_orn"]
    reference = reference / reference.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = reference.unbind(-1)
    roll0 = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch0 = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    yaw0 = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    sensitive = profile["direction_sensitive"]
    long_axis = profile["top_long_axis_world_xy"]
    short_axis = profile["top_short_axis_world_xy"]
    long_yaw = torch.atan2(long_axis[:, 1], long_axis[:, 0])
    short_yaw = torch.atan2(short_axis[:, 1], short_axis[:, 0])

    def nearest_axis_delta(angle):
        return 0.5 * torch.atan2((2 * angle).sin(), (2 * angle).cos())

    # An unoriented footprint axis has two equivalent signs. Choose the one
    # closest to the measured EE reference, never a fixed roll or body heading.
    yaw = yaw0 + torch.where(~top & sensitive, nearest_axis_delta(long_yaw - yaw0), 0)
    roll = roll0 + torch.where(top & sensitive, nearest_axis_delta(yaw0 - short_yaw - roll0), 0)
    pitch = torch.where(top, torch.pi / 2, torch.zeros_like(pitch0))
    reference_rpy = torch.stack((roll0, pitch0, yaw0), -1)
    target_rpy = torch.stack((roll, pitch, yaw), -1)
    # Side pitching uses the robot's physical heading plane, not an Euler
    # decomposition about the already rolled camera/tool frame. This is one
    # pitch-axis rotation; no separate roll/yaw is added for insensitive shapes.
    bw, bx, by, bz = state["root_states"][:, 3:7].unbind(-1)
    heading = torch.atan2(2 * (bw * bz + bx * by), 1 - 2 * (by * by + bz * bz))
    pitch_axis = torch.stack((-heading.sin(), heading.cos(), heading * 0), -1)
    forward = _quat_rotate(reference, reference.new_tensor([1, 0, 0]))
    crossed = torch.cross(pitch_axis, forward, dim=-1)
    side_pitch = nearest_axis_delta(torch.atan2(-forward[:, 2], crossed[:, 2]))
    pitched = _quat_multiply(
        torch.cat(
            ((side_pitch / 2).cos()[:, None], pitch_axis * (side_pitch / 2).sin()[:, None]), -1
        ),
        reference,
    )
    pitched_axis = _quat_rotate(pitched, reference.new_tensor([1, 0, 0]))
    pitched_yaw = torch.atan2(pitched_axis[:, 1], pitched_axis[:, 0])
    side_yaw = torch.where(sensitive, nearest_axis_delta(long_yaw - pitched_yaw), 0)
    rule = {
        "reference_ee_rpy_rad": reference_rpy,
        "target_ee_rpy_rad": target_rpy,
        "reference_ee_quaternion": reference,
        "side_pitch_axis_world": pitch_axis,
        "side_pitch_delta_rad": side_pitch,
        "side_yaw_delta_rad": side_yaw,
        "ee_additional_roll_rad": torch.where(top & sensitive, roll - roll0, 0),
        "ee_additional_yaw_rad": torch.where(~top & sensitive, side_yaw, 0),
        "mode": torch.where(top, 0, 1),
    }
    result = grasp_orientation_at(rule, reference.new_ones(len(reference), 1))[:, 0]
    qw, qx, qy, qz = result.unbind(-1)
    actual_rpy = torch.stack(
        (
            torch.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)),
            torch.asin((2 * (qw * qy - qz * qx)).clamp(-1, 1)),
            torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)),
        ),
        -1,
    )
    reported_rpy = torch.where(top[:, None], target_rpy, actual_rpy)
    rule["target_ee_rpy_rad"] = reported_rpy
    return result, {
        **rule,
        "ee_roll_rad": reported_rpy[:, 0],
        "ee_pitch_rad": reported_rpy[:, 1],
        "ee_yaw_rad": reported_rpy[:, 2],
    }


def grasp_orientation_at(rule, progress):
    """Apply pitch plus only the additional axes permitted by placement rules."""
    reference = rule["reference_ee_rpy_rad"][:, None]
    delta = rule["target_ee_rpy_rad"][:, None] - reference
    top_q = _euler_xyz_quat(reference + progress[..., None] * delta)
    pitch = progress * rule["side_pitch_delta_rad"][:, None]
    rotation = torch.cat(
        (
            (pitch / 2).cos()[..., None],
            rule["side_pitch_axis_world"][:, None] * (pitch / 2).sin()[..., None],
        ),
        -1,
    )
    side_q = _quat_multiply(rotation, rule["reference_ee_quaternion"][:, None])
    yaw = progress * rule["side_yaw_delta_rad"][:, None]
    yaw_q = torch.stack(((yaw / 2).cos(), yaw * 0, yaw * 0, (yaw / 2).sin()), -1)
    side_q = _quat_multiply(yaw_q, side_q)
    return torch.where((rule["mode"] == 0)[:, None, None], top_q, side_q)


def grasp_rotation_travel(rule):
    top = (rule["target_ee_rpy_rad"] - rule["reference_ee_rpy_rad"]).abs().sum(-1)
    side = rule["side_pitch_delta_rad"].abs() + rule["side_yaw_delta_rad"].abs()
    return torch.where(rule["mode"] == 0, top, side)
