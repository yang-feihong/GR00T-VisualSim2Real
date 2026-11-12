"""B2Z1 and closed-door geometry used to validate randomized reset states."""

from __future__ import annotations

from gr00t.rl.robot_control.kinematics import (
    quaternion_xyzw_to_matrix,
    b2z1_gripper_collision_obb,
    oriented_boxes_overlap,
)


import torch


# The union of the refined fixed and moving gripper collision hulls at the
# closed reset position, expressed in gripper_link coordinates. These bounds
# are derived from the OBJ vertices referenced by the production URDF.


def closed_door_obstacle_obbs(
    door_root_position: torch.Tensor,
    door_root_quaternion_wxyz: torch.Tensor,
    door_width: torch.Tensor,
    door_height: torch.Tensor,
    door_handle_height: torch.Tensor,
    door_handle_width: torch.Tensor,
    door_open_lr: torch.Tensor,
    door_axle_length: torch.Tensor,
    door_handle_length: torch.Tensor,
    door_handle_radius: torch.Tensor,
    total_wall_height: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return panel, handle, latch, and frame OBBs for a closed door."""
    door_axes = quaternion_xyzw_to_matrix(
        door_root_quaternion_wxyz[..., (1, 2, 3, 0)]
    )
    dtype = door_root_position.dtype
    device = door_root_position.device
    batch_shape = door_root_position.shape[:-1]
    zero = torch.zeros(batch_shape, dtype=dtype, device=device)

    def world_center(local_center: torch.Tensor) -> torch.Tensor:
        return door_root_position.unsqueeze(-2) + torch.matmul(
            local_center, door_axes.transpose(-1, -2)
        )

    half_width = 0.5 * door_width
    panel_center_local = torch.stack((zero, zero, 0.5 * door_height), dim=-1)
    panel_half = torch.stack(
        (torch.full_like(zero, 0.02), half_width - 0.002, 0.5 * door_height - 0.002),
        dim=-1,
    )

    handle_axis_y = (half_width - door_handle_width) * door_open_lr
    handle_center_y = handle_axis_y - 0.5 * door_handle_length * door_open_lr
    handle_center_local = torch.stack(
        (zero, handle_center_y, door_handle_height), dim=-1
    )
    handle_half = torch.stack(
        (
            0.5 * door_axle_length + door_handle_radius,
            0.5 * door_handle_length + door_handle_radius,
            door_handle_radius,
        ),
        dim=-1,
    )

    latch_center_local = torch.stack(
        (
            zero,
            (half_width - 0.005) * door_open_lr,
            door_handle_height,
        ),
        dim=-1,
    )
    latch_half = latch_center_local.new_tensor([0.008, 0.025, 0.008]).expand_as(latch_center_local)

    total_half_width = torch.full_like(half_width, 10.0)
    side_half_width = 0.5 * (total_half_width - half_width)
    side_center_offset = half_width + side_half_width
    side_half = torch.stack(
        (
            torch.full_like(zero, 0.05),
            side_half_width,
            0.5 * total_wall_height,
        ),
        dim=-1,
    )
    left_center_local = torch.stack(
        (
            torch.full_like(zero, -0.02),
            side_center_offset,
            0.5 * total_wall_height,
        ),
        dim=-1,
    )
    right_center_local = left_center_local.clone()
    right_center_local[..., 1] *= -1.0

    top_center_local = torch.stack(
        (
            torch.full_like(zero, -0.02),
            zero,
            door_height + 0.5 * (total_wall_height - door_height),
        ),
        dim=-1,
    )
    top_half = torch.stack(
        (
            torch.full_like(zero, 0.05),
            half_width,
            0.5 * (total_wall_height - door_height),
        ),
        dim=-1,
    )

    local_centers = torch.stack(
        (
            panel_center_local,
            handle_center_local,
            latch_center_local,
            left_center_local,
            right_center_local,
            top_center_local,
        ),
        dim=-2,
    )
    half_extents = torch.stack(
        (panel_half, handle_half, latch_half, side_half, side_half, top_half), dim=-2
    )
    centers = world_center(local_centers)
    axes = door_axes.unsqueeze(-3).expand(batch_shape + (6, 3, 3))
    return centers, axes, half_extents


def initial_gripper_door_collision(
    root_position: torch.Tensor,
    root_quaternion_xyzw: torch.Tensor,
    arm_joint_position: torch.Tensor,
    door_root_position: torch.Tensor,
    door_root_quaternion_wxyz: torch.Tensor,
    door_width: torch.Tensor,
    door_height: torch.Tensor,
    door_handle_height: torch.Tensor,
    door_handle_width: torch.Tensor,
    door_open_lr: torch.Tensor,
    door_axle_length: torch.Tensor,
    door_handle_length: torch.Tensor,
    door_handle_radius: torch.Tensor,
    total_wall_height: torch.Tensor,
    *,
    separation_margin: float,
) -> torch.Tensor:
    """Return whether the closed gripper overlaps any closed-door collider proxy."""
    gripper_center, gripper_axes, gripper_half = b2z1_gripper_collision_obb(
        root_position, root_quaternion_xyzw, arm_joint_position
    )
    obstacle_center, obstacle_axes, obstacle_half = closed_door_obstacle_obbs(
        door_root_position,
        door_root_quaternion_wxyz,
        door_width,
        door_height,
        door_handle_height,
        door_handle_width,
        door_open_lr,
        door_axle_length,
        door_handle_length,
        door_handle_radius,
        total_wall_height,
    )
    return oriented_boxes_overlap(
        gripper_center.unsqueeze(-2),
        gripper_axes.unsqueeze(-3),
        gripper_half.unsqueeze(-2),
        obstacle_center,
        obstacle_axes,
        obstacle_half,
        separation_margin=separation_margin,
    ).any(dim=-1)
