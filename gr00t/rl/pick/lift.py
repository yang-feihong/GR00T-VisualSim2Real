"""Continuous open-loop lift/recovery commands, anchored to the last EE command."""

import torch


def vertical_command_path(
    command,
    physical,
    orientation,
    end_z,
    dt,
    *,
    capacity=4096,
    speed=0.05,
    release_height=None,
    end_xy=None,
):
    end = physical.clone()
    end[:, 2] = torch.maximum(end_z, physical[:, 2])
    distance = (end - command).norm(dim=-1)
    release_span = None
    if release_height is not None:
        release_span = torch.where(
            release_height > physical[:, 2], release_height - physical[:, 2], 0.10
        ).clamp_min(0.001)
        rise = (end[:, 2] - physical[:, 2]).clamp_min(0)
        distance = (end - physical).norm(dim=-1) + (command - physical).norm(
            dim=-1
        ) * 1.875 * rise / release_span
    horizontal_span = None
    if end_xy is not None:
        rise = (end[:, 2] - physical[:, 2]).clamp_min(0.001)
        horizontal_span = (rise - 0.04).clamp_min(0.03)
        travel = (end_xy - physical[:, :2]).norm(dim=-1)
        distance = distance + 1.875 * travel * rise / horizontal_span
    lengths = (1.875 * distance / (speed * dt)).ceil().long().clamp_min(1) + 1
    torch._assert_async((lengths <= capacity).all(), "Vertical EE trajectory exceeds capacity")
    t = (torch.arange(capacity, device=command.device)[None] / (lengths[:, None] - 1)).clamp_max(1)
    blend = t.pow(3) * (10 + t * (-15 + 6 * t))
    intended = physical[:, None] + blend[..., None] * (end - physical)[:, None]
    if end_xy is not None:
        progress = ((intended[..., 2] - physical[:, 2:3] - 0.04) / horizontal_span[:, None]).clamp(
            0, 1
        )
        horizontal = progress.pow(3) * (10 + progress * (-15 + 6 * progress))
        intended[..., :2] += horizontal[..., None] * (end_xy - physical[:, :2])[:, None]
    offset = (1 - blend[..., None]) * (command - physical)[:, None]
    if release_span is not None:
        height_progress = ((intended[..., 2] - physical[:, 2:3]) / release_span[:, None]).clamp(
            0, 1
        )
        release = height_progress.pow(3) * (10 + height_progress * (-15 + 6 * height_progress))
        offset[..., 2] = (1 - release) * (command[:, 2] - physical[:, 2])[:, None]
    positions = intended + offset
    positions[..., 2] = positions[..., 2].cummax(1).values
    q = orientation[:, None].expand(-1, capacity, -1)
    return (
        (positions, q, lengths),
        intended,
        {
            "previous_command_world_m": command.clone(),
            "previous_physical_reference_world_m": physical.clone(),
            "initial_command_offset_m": command - physical,
            "end_ee_world": end,
            "reference_samples": lengths,
            "speed_limit_m_s": speed,
            "open_loop": True,
        },
    )


def plan_continuous_lift(
    state,
    command,
    physical,
    orientation,
    ground_z,
    dt,
    *,
    capacity=4096,
    minimum_object_height=None,
    end_xy=None,
):
    actual = state["ee_pos"]
    object_height = state["object_state"][:, 2]
    # Preserve the existing 30cm object/EE floor clearance; require another
    # 10cm of actual object rise from this grasp, including after a retry.
    required_object = torch.maximum(object_height + 0.10, ground_z + 0.30)
    if minimum_object_height is not None:
        required_object = torch.maximum(required_object, minimum_object_height)
    rise = (required_object - object_height).clamp_min(0) + 0.012
    end_z = torch.maximum(actual[:, 2] + rise, ground_z + 0.312)
    path, intended, report = vertical_command_path(
        command,
        physical,
        orientation,
        end_z,
        dt,
        capacity=capacity,
        release_height=ground_z + 0.30,
        end_xy=end_xy,
    )
    report.update(
        start_ee_world=actual.clone(),
        seated_object_height_world_m=object_height.clone(),
        required_object_height_world_m=required_object,
        target_object_height_world_m=object_height + report["end_ee_world"][:, 2] - actual[:, 2],
        measured_object_ee_offset_world_m=state["object_state"][:, :3] - actual,
    )
    return path, intended, report
