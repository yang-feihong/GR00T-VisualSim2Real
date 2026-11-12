"""Continuous open-loop lift/recovery commands, anchored to the last EE command."""

import torch


LIFT_TARGET_MIN_M = 0.10
LIFT_ACCEPTANCE_MIN_M = 0.09
LIFT_HEIGHT_TARGET_MIN_M = 0.30
LIFT_HEIGHT_ACCEPTANCE_MIN_M = 0.29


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
    end_orientation=None,
    angular_speed=0.25,
):
    end = physical.clone()
    end[:, 2] = torch.maximum(end_z, physical[:, 2])
    distance = (end - command).norm(dim=-1)
    release_span = None
    if release_height is not None:
        release_span = torch.where(
            release_height > physical[:, 2], release_height - physical[:, 2], 0.10
        ).clamp_min(0.03)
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
    duration = 1.875 * distance / speed
    if end_orientation is not None:
        angle = 2 * (orientation * end_orientation).sum(-1).abs().clamp(0, 1).acos()
        rise = (end[:, 2] - physical[:, 2]).clamp_min(.001)
        rotation_span = (rise - .04).clamp_min(.001)
        # Two smoothstep derivatives: vertical retiming and rotation versus rise.
        duration = torch.maximum(duration, 1.875**2 * rise / rotation_span * angle / angular_speed)
    requested = (duration / dt).ceil().long().clamp_min(1) + 1
    exceeded = ~torch.isfinite(distance) | (requested > capacity)
    # A bad row must not poison the whole CUDA context. Return an inert hold
    # and diagnostics so the stage planner can fail only this seed.
    lengths = torch.where(exceeded, torch.ones_like(requested), requested)
    t = (torch.arange(capacity, device=command.device)[None] / (lengths[:, None] - 1).clamp_min(1)).clamp_max(1)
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
    positions = torch.where(exceeded[:, None, None], command[:, None], positions)
    intended = torch.where(exceeded[:, None, None], physical[:, None], intended)
    q = orientation[:, None].expand(-1, capacity, -1)
    if end_orientation is not None:
        from gr00t.rl.robot_control.planning_geometry import _slerp
        progress = ((intended[..., 2] - physical[:, 2:3] - .04) / rotation_span[:, None]).clamp(0, 1)
        rotation = progress.pow(3) * (10 + progress * (-15 + 6 * progress))
        q = _slerp(q, end_orientation[:, None].expand_as(q), rotation)
        q = torch.where(exceeded[:, None, None], orientation[:, None], q)
    return (
        (positions, q, lengths),
        intended,
        {
            "previous_command_world_m": command.clone(),
            "previous_physical_reference_world_m": physical.clone(),
            "initial_command_offset_m": command - physical,
            "end_ee_world": end,
            "reference_samples": lengths,
            "requested_reference_samples": requested,
            "trajectory_capacity_exceeded": exceeded,
            "speed_limit_m_s": speed,
            "open_loop": True,
            "angular_speed_limit_rad_s": angular_speed,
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
    end_orientation=None,
):
    actual = state["ee_pos"]
    object_height = state["object_state"][:, 2]
    # Preserve the existing 30cm object/EE floor clearance; require another
    # 10cm of actual object rise from this grasp, including after a retry.
    required_object = torch.maximum(object_height + LIFT_TARGET_MIN_M, ground_z + LIFT_HEIGHT_TARGET_MIN_M)
    if minimum_object_height is not None:
        required_object = torch.maximum(required_object, minimum_object_height)
    rise = (required_object - object_height).clamp_min(0) + 0.012
    end_z = torch.maximum(actual[:, 2] + rise, ground_z + LIFT_HEIGHT_TARGET_MIN_M + 0.012)
    path, intended, report = vertical_command_path(
        command,
        physical,
        orientation,
        end_z,
        dt,
        capacity=capacity,
        release_height=ground_z + LIFT_HEIGHT_TARGET_MIN_M,
        end_xy=end_xy,
        end_orientation=end_orientation,
    )
    report.update(
        start_ee_world=actual.clone(),
        seated_object_height_world_m=object_height.clone(),
        required_object_height_world_m=required_object,
        target_object_height_world_m=object_height + report["end_ee_world"][:, 2] - actual[:, 2],
        measured_object_ee_offset_world_m=state["object_state"][:, :3] - actual,
    )
    return path, intended, report
