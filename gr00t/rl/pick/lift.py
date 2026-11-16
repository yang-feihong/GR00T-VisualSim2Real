"""Continuous open-loop lift/recovery commands, anchored to the last EE command."""

import torch

from gr00t.rl.robot_control.precision import planning_precision


LIFT_TARGET_MIN_M = 0.10
LIFT_ACCEPTANCE_MIN_M = 0.09
LIFT_HEIGHT_TARGET_MIN_M = 0.30
LIFT_HEIGHT_ACCEPTANCE_MIN_M = 0.29


@planning_precision
def vertical_command_path(
    command,
    physical,
    orientation,
    end_z,
    dt,
    *,
    capacity=4096,
    speed=0.05,
    end_xy=None,
    end_orientation=None,
    angular_speed=0.25,
):
    end = physical.clone()
    end[:, 2] = torch.maximum(end_z, physical[:, 2])
    if end_xy is not None:
        end[:, :2] = end_xy
    # Bound both the EE command and the collision-check reference speed.
    distance = torch.maximum(
        (end - physical).norm(dim=-1), (end - command).norm(dim=-1)
    )
    duration = distance / speed
    if end_orientation is not None:
        angle = 2 * (orientation * end_orientation).sum(-1).abs().clamp(0, 1).acos()
        duration = torch.maximum(duration, angle / angular_speed)
    requested = (duration / dt).ceil().long().clamp_min(1) + 1
    exceeded = ~torch.isfinite(duration) | (requested > capacity)
    # A bad row must not poison the whole CUDA context. Return an inert hold
    # and diagnostics so the stage planner can fail only this seed.
    lengths = torch.where(exceeded, torch.ones_like(requested), requested)
    t = (torch.arange(capacity, device=command.device, dtype=command.dtype)[None] / (lengths[:, None] - 1).clamp_min(1)).clamp_max(1)
    intended = physical[:, None] + t[..., None] * (end - physical)[:, None]
    positions = command[:, None] + t[..., None] * (end - command)[:, None]
    positions = torch.where(exceeded[:, None, None], command[:, None], positions)
    intended = torch.where(exceeded[:, None, None], physical[:, None], intended)
    q = orientation[:, None].expand(-1, capacity, -1)
    if end_orientation is not None:
        from gr00t.rl.robot_control.planning_geometry import _slerp
        q = _slerp(q, end_orientation[:, None].expand_as(q), t)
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


@planning_precision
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
    # Target object/EE height is at least 30cm above ground, with at least
    # 10cm of object rise from this grasp, including after a retry.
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
