"""Orientation samples used only to audit asset shapes before scene generation.

Execution grasp directions come from placement rules in rule_grasp.py.
"""

import math

import torch

from gr00t.rl.robot_control.motion_math import _euler_xyz_quat, _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate, align_vectors
from gr00t.rl.pick.planning import grasp_aperture_angle
from gr00t.rl.pick.pocket import gripper_pocket_geometry

BALANCED_ASSET_PITCH_OFFSETS_DEG = (0.0, -5.0, 5.0, -10.0, 10.0)


def asset_orientation_bank(object_orientation, object_size=None):
    """Scan-relative orientations keep narrow feasible pinches independent of world yaw."""
    reference = object_orientation
    roll, pitch, yaw = torch.meshgrid(
        torch.arange(8, device=reference.device, dtype=reference.dtype) * (math.pi / 4),
        torch.arange(-3, 4, device=reference.device, dtype=reference.dtype) * (math.pi / 6),
        torch.arange(8, device=reference.device, dtype=reference.dtype) * (math.pi / 4),
        indexing="ij",
    )
    local = _euler_xyz_quat(torch.stack((roll, pitch, yaw), -1).reshape(-1, 3))
    local = local[None].expand(len(reference), -1, -1)
    if object_size is not None:
        center = reference.new_zeros(len(reference), 3)
        _, balanced, _ = asset_pose_bank(
            center,
            center[:, 0],
            object_size,
            center + reference.new_tensor([0, 0, 0.5]),
            reference_orientation=reference.new_tensor([[1, 0, 0, 0]]).expand(len(reference), -1),
        )
        local = torch.cat((local, balanced), 1)
    return _quat_multiply(reference[:, None], local)


def asset_balanced_orientations(
    headings, sizes, pitch_offsets_deg=BALANCED_ASSET_PITCH_OFFSETS_DEG, *, candidate_indices=None
):
    """Shared hinged-jaw bisectors; optional indices avoid expanding the full bank."""
    offsets = headings.new_tensor(pitch_offsets_deg) * (math.pi / 180)
    yaw_offsets = headings.new_tensor([0, -45, 45, -90, 90, -135, 135, 180]) * (math.pi / 180)
    if candidate_indices is None:
        candidate_indices = torch.arange(len(offsets) * 16, device=headings.device)[None].expand(
            len(headings), -1
        )
    if candidate_indices.ndim != 2 or candidate_indices.shape[0] != len(headings):
        raise ValueError("Balanced orientation indices require (environments, choices)")
    aperture = grasp_aperture_angle(sizes)[:, None]
    opposite = candidate_indices.div(8, rounding_mode="floor").remainder(2).bool()
    pitch = torch.where(opposite, math.pi / 2 + aperture / 2, math.pi / 2 - aperture / 2)
    pitch = pitch + offsets[candidate_indices.div(16, rounding_mode="floor")]
    yaw = headings[:, None] + yaw_offsets[candidate_indices.remainder(8)]
    roll = torch.where(opposite, torch.zeros_like(pitch), torch.full_like(pitch, math.pi))
    return _euler_xyz_quat(torch.stack((roll, pitch, yaw), -1))


def asset_pose_bank(
    object_centers,
    headings,
    object_size,
    approach_origins,
    balanced_pitch_offsets_deg=BALANCED_ASSET_PITCH_OFFSETS_DEG,
    *,
    pitch_step_deg=15.0,
    reference_orientation=None,
):
    """Candidate directions vary continuously with arm-to-object elevation."""
    toward = object_centers - approach_origins
    yaw_options = object_centers.new_tensor([0, -45, 45, -90, 90, -135, 135, 180]) * (math.pi / 180)
    if reference_orientation is None:
        roll = object_centers.new_tensor([0, -45, 45, -90, 90, -135, 135, 180]) * (math.pi / 180)
        preferred_pitch = torch.atan2(-toward[:, 2], toward[:, :2].norm(dim=-1))
        pitch = torch.arange(
            -60, 60.0001, pitch_step_deg, device=object_centers.device, dtype=object_centers.dtype
        ) * (math.pi / 180)
        roll, pitch, yaw_offsets = torch.meshgrid(roll, pitch, yaw_options, indexing="ij")
        roll, pitch, yaw_offsets = roll.flatten(), pitch.flatten(), yaw_offsets.flatten()
        yaw = headings[:, None] + yaw_offsets
        pitch = (preferred_pitch[:, None] + pitch).clamp(-math.pi / 6, 5 * math.pi / 6)
        orientation = _euler_xyz_quat(torch.stack((roll[None].expand_as(yaw), pitch, yaw), -1))
    else:
        source = _quat_rotate(
            reference_orientation, object_centers.new_tensor([1, 0, 0]).expand_as(toward)
        )
        center = align_vectors(source, toward, reference_orientation)
        radius, azimuth = torch.meshgrid(
            torch.arange(
                pitch_step_deg,
                60.0001,
                pitch_step_deg,
                device=object_centers.device,
                dtype=object_centers.dtype,
            )
            * (math.pi / 180),
            torch.arange(8, device=object_centers.device, dtype=object_centers.dtype)
            * (math.pi / 4),
            indexing="ij",
        )
        radius, azimuth = radius.flatten(), azimuth.flatten()
        local = torch.stack(
            (radius.cos(), radius.sin() * azimuth.cos(), radius.sin() * azimuth.sin()), -1
        )
        local = torch.cat((local.new_tensor([[1, 0, 0]]), local))
        axes = _quat_rotate(center[:, None], local[None])
        axes = torch.cat((axes, axes.new_tensor([[[0, 0, -1]]]).expand(len(axes), -1, -1)), 1)
        reference = reference_orientation[:, None].expand(-1, axes.shape[1], -1)
        aligned = align_vectors(
            source[:, None].expand_as(axes).flatten(0, 1),
            axes.flatten(0, 1),
            reference.flatten(0, 1),
        ).reshape_as(reference)
        roll = object_centers.new_tensor(
            [
                0,
                -22.5,
                22.5,
                -45,
                45,
                -67.5,
                67.5,
                -90,
                90,
                -112.5,
                112.5,
                -135,
                135,
                -157.5,
                157.5,
                180,
            ]
        ) * (math.pi / 180)
        twist = torch.stack(((roll / 2).cos(), (roll / 2).sin(), roll * 0, roll * 0), -1)
        orientation = _quat_multiply(aligned[:, :, None], twist[None, None]).flatten(1, 2)
    # The moving jaw is hinged, not parallel. Place the closing-plane bisector
    # horizontally; friction still has to resist the wedge's ejection force.
    sizes = torch.as_tensor(object_size, device=object_centers.device, dtype=object_centers.dtype)
    if sizes.ndim == 1:
        sizes = sizes[None].expand(len(object_centers), -1)
    if sizes.shape != (len(object_centers), 3):
        raise ValueError("Object sizes must have shape (3,) or (environments, 3)")
    balanced = asset_balanced_orientations(headings, sizes, balanced_pitch_offsets_deg)
    orientation = torch.cat((balanced, orientation), dim=1)
    if reference_orientation is not None:
        # A top-down pinch has a continuous axial degree of freedom. Refine it
        # uniformly without multiplying every other approach-direction sample.
        roll_index = torch.arange(1, 64, device=object_centers.device)
        roll_index = roll_index[roll_index.remainder(4) != 0]
        fine_roll = roll_index.to(object_centers.dtype) * (2 * math.pi / 64)
        fine_twist = torch.stack(
            ((fine_roll / 2).cos(), (fine_roll / 2).sin(), fine_roll * 0, fine_roll * 0), -1
        )
        fine_vertical = _quat_multiply(aligned[:, -1:, None], fine_twist[None, None]).flatten(1, 2)
        orientation = torch.cat((orientation, fine_vertical), 1)
    pocket = gripper_pocket_geometry(str(object_centers.device), object_centers.dtype)
    radius = sizes[:, :2].amin(-1) / 2
    # An initial audit pose only, never a root-clearance acceptance test.
    offset = torch.stack(
        (pocket["audit_seed_x"] + radius + 0.0015, radius * 0, pocket["fixed_plane_z"] + radius),
        -1,
    )
    offset = offset[:, None].expand(*orientation.shape[:-1], 3)
    position = object_centers[:, None] - _quat_rotate(orientation, offset)
    axis = _quat_rotate(orientation, object_centers.new_tensor([1, 0, 0]).expand_as(position))
    return position, orientation, axis
