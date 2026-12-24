"""Pure schema and boundary logic for DATA_STANARD.md v1.0."""

from __future__ import annotations

from gr00t.rl.data_collection.schema import (
    CONTROL_HZ,
    OBSERVATION_STATE_NAMES,
    ACTION_NAMES,
    StageBoundary,
    BoundaryResult,
)


import numpy as np
from gr00t.rl.robot_control.motion_limits import GRIPPER_COMMAND_MAX_SPEED_RAD_S


TERMINAL_STABILITY_FRAMES = CONTROL_HZ
TERMINAL_BASE_LINEAR_SPEED_M_S = 0.05
TERMINAL_BASE_ANGULAR_SPEED_RAD_S = 0.05
TERMINAL_ARM_JOINT_SPEED_RAD_S = 0.05
TERMINAL_GRIPPER_SPEED_RAD_S = 0.05
TERMINAL_DOOR_SPEED_RAD_S = np.deg2rad(2.0)


assert len(OBSERVATION_STATE_NAMES) == 58
assert len(ACTION_NAMES) == 25


AUTOOPEN_HANDLE_PRESS_STAGES = frozenset(
    {
        "GRASP_HANDLE",
        "PRESS_HANDLE",
        "OPEN_DOOR_WITH_HANDLE",
        "RESET_HANDLE",
        "RELEASE_HANDLE",  # Legacy recordings; no longer an execution state.
        "STOW_ARM_AND_CLOSE_GRIPPER",
    }
)
AUTOOPEN_TRAVERSAL_STAGES = frozenset(
    {
        "MOVE_TO_GAP_STATION",
        "INSERT_INTO_DOOR_GAP",
        "PRY_DOOR_OPEN",
        "STOW_ARM_AFTER_PULL",
        "FOLLOW_WALL_TO_PANEL",
        "MOVE_TO_PANEL_STATION",
        "MOVE_TO_PANEL_STANDOFF",
        "PUSH_PANEL_OPEN",
        "STOW_ARM_AFTER_PUSH",
        "ADVANCE_TO_NEXT_PUSH_STATION",
        "PASS_THROUGH_DOORWAY",
        "SUCCESS",
    }
)


def physical_phase_for_autoopen_stage(stage_name: str) -> str:
    """Map the authoritative AutoOpen FSM stage to the three data phases."""
    if stage_name == "APPROACH_HANDLE":
        return "approach"
    if stage_name in AUTOOPEN_HANDLE_PRESS_STAGES:
        return "handle_press"
    if stage_name in AUTOOPEN_TRAVERSAL_STAGES:
        return "traversal"
    return "pre_roll"


def expert_approach_gripper_violations(gripper, expert, phases):
    """Check expert closing, allowing only the execution limiter's inherited slew."""
    gripper = np.asarray(gripper, dtype=np.float64)
    approach = expert & (phases == "approach")
    violations = approach & (~np.isfinite(gripper) | (np.abs(gripper) > 1.0e-6))
    starts = np.flatnonzero(approach & ~np.r_[False, approach[:-1]])
    step = GRIPPER_COMMAND_MAX_SPEED_RAD_S / CONTROL_HZ
    for start in starts:
        if start == 0 or expert[start - 1]:
            continue
        # The first real expert command asks for zero. Its published target
        # can only approach zero at the same rate used by TensorCommandBuffers.
        expected = gripper[start - 1]
        for frame in range(start, len(gripper)):
            if not approach[frame] or not np.isfinite(expected):
                break
            expected += np.clip(-expected, -step, step)
            if not np.isclose(gripper[frame], expected, atol=1.0e-6, rtol=0.):
                break
            violations[frame] = False
            if abs(expected) <= 1.0e-6:
                break
    return violations


def derive_stage_boundaries(
    *,
    autoopen_stages,
    base_commands,
    arm_teleop_inactive,
    arm_reset,
    gripper_targets,
    terminal_robot_clear,
    terminal_actual_stable=None,
    control_sources=None,
    expert_command_mask=None,
):
    """Derive physical phases from the authoritative per-frame AutoOpen FSM."""
    base_commands = np.asarray(base_commands, dtype=np.float64)
    if base_commands.ndim != 2 or base_commands.shape[1] != 3:
        raise ValueError("base_commands must have shape [frames, 3]")
    frames = len(base_commands)
    stages = np.asarray(autoopen_stages, dtype=object)
    inactive = np.asarray(arm_teleop_inactive, dtype=bool)
    reset = np.asarray(arm_reset, dtype=bool)
    gripper = np.asarray(gripper_targets, dtype=np.float64)
    robot_clear = np.asarray(terminal_robot_clear, dtype=bool)
    actual_stable = (
        np.ones(frames, dtype=bool)
        if terminal_actual_stable is None
        else np.asarray(terminal_actual_stable, dtype=bool)
    )
    if any(
        array.shape != (frames,)
        for array in (stages, inactive, reset, gripper, robot_clear, actual_stable)
    ):
        raise ValueError("all boundary signals must have the same frame count")

    moving = np.max(np.abs(base_commands), axis=1) > 0.03
    phase_by_fsm = np.asarray(
        [physical_phase_for_autoopen_stage(str(stage)) for stage in stages],
        dtype=object,
    )
    sources = (np.full(frames, "expert", dtype=object) if control_sources is None
               else np.asarray(control_sources, dtype=object))
    if sources.shape != (frames,):
        raise ValueError("control sources must have the same frame count")
    expert = sources == "expert"
    if expert_command_mask is not None:
        mask = np.asarray(expert_command_mask, dtype=bool)
        if mask.shape != (frames,):
            raise ValueError("expert command mask must have the same frame count")
        expert &= mask
    reasons = []
    unknown = expert & ~np.isin(phase_by_fsm, ("approach", "handle_press", "traversal"))
    if np.any(unknown):
        reasons.append("expert_frames_outside_three_phases")
    if np.any(expert_approach_gripper_violations(gripper, expert, phase_by_fsm)):
        reasons.append("gripper_not_closed_during_approach")
    handle = expert & (phase_by_fsm == "handle_press")
    if np.any(moving[handle]):
        reasons.append("base_moved_during_handle_press")
    if np.any(reset[handle]):
        reasons.append("arm_reset_during_handle_press")
    # Each uninterrupted expert approach must stop before entering handle work.
    # Model frames cannot supply the expert's required stopping witness.
    for frame in range(1, frames):
        if (expert[frame - 1] and expert[frame]
                and phase_by_fsm[frame - 1] == "approach"
                and phase_by_fsm[frame] == "handle_press"):
            start = frame - 25
            if (start < 0 or not np.all(expert[start:frame])
                    or not np.all(phase_by_fsm[start:frame] == "approach")
                    or np.any(moving[start:frame])):
                reasons.append("approach_missing_25_frame_stop")
    terminal_hold = ~moving & inactive & ~reset & robot_clear & actual_stable
    terminal_start = frames
    while terminal_start > 0 and terminal_hold[terminal_start - 1]:
        terminal_start -= 1
    if frames - terminal_start < TERMINAL_STABILITY_FRAMES:
        reasons.append("missing_50_frame_terminal_hold")
        terminal_start = frames
    # Mixed control may revisit phases. The per-frame labels are authoritative;
    # interval envelopes remain available for existing report consumers.
    boundaries = {}
    for name in ("approach", "handle_press", "traversal"):
        indices = np.flatnonzero(expert & (phase_by_fsm == name))
        if len(indices):
            boundaries[name] = StageBoundary(int(indices[0]), int(indices[-1]) + 1,
                                             "expert_fsm_phase_envelope")
    phase = np.where(expert, phase_by_fsm,
                     np.where(sources == "expert", "handoff_hold", "model")).tolist()
    phase[terminal_start:] = ["terminal_hold"] * (frames - terminal_start)
    return BoundaryResult(boundaries, tuple(phase), tuple(dict.fromkeys(reasons)))
