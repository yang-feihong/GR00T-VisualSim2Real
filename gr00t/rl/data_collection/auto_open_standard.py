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
        "MOVE_TO_PREGRASP",
        "OPEN_GRIPPER",
        "INSERT_AROUND_HANDLE",
        "GRASP_HANDLE",
        "PRESS_HANDLE",
        "OPEN_DOOR_WITH_HANDLE",
        "RESET_HANDLE",
        "RELEASE_HANDLE",
        "WITHDRAW_FROM_HANDLE",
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


def _first_sustained(mask: np.ndarray, length: int, start: int = 0):
    if length <= 0:
        raise ValueError("sustained length must be positive")
    run = 0
    for index in range(start, len(mask)):
        run = run + 1 if bool(mask[index]) else 0
        if run >= length:
            return index - length + 1
    return None


def derive_stage_boundaries(
    *,
    autoopen_stages,
    base_commands,
    arm_teleop_inactive,
    arm_reset,
    gripper_targets,
    terminal_robot_clear,
    terminal_actual_stable=None,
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
    approach_start = next(
        (index for index, phase in enumerate(phase_by_fsm) if phase == "approach"),
        None,
    )
    reasons = []
    if approach_start is None:
        return BoundaryResult(
            {}, tuple("pre_roll" for _ in range(frames)), ("missing_approach_stage",)
        )

    stage2_start = next(
        (
            index
            for index in range(approach_start + 1, frames)
            if phase_by_fsm[index] == "handle_press"
        ),
        None,
    )
    if stage2_start is None:
        reasons.append("missing_handle_press_start")
        return BoundaryResult({}, tuple("pre_roll" for _ in range(frames)), tuple(reasons))
    if stage2_start < 25 or np.any(moving[stage2_start - 25 : stage2_start]):
        reasons.append("approach_missing_25_frame_stop")
    if np.any(~inactive[approach_start:stage2_start]) or np.any(reset[approach_start:stage2_start]):
        reasons.append("arm_not_inactive_during_approach")
    if np.any(np.abs(gripper[approach_start:stage2_start]) > 1.0e-6):
        reasons.append("gripper_not_closed_during_approach")

    stage3_start = next(
        (
            index
            for index in range(stage2_start + 1, frames)
            if phase_by_fsm[index] == "traversal"
        ),
        None,
    )
    if stage3_start is None:
        reasons.append("missing_traversal_start")
        return BoundaryResult({}, tuple("pre_roll" for _ in range(frames)), tuple(reasons))
    if np.any(moving[stage2_start:stage3_start]):
        reasons.append("base_moved_during_handle_press")
    if np.any(reset[stage2_start:stage3_start]):
        reasons.append("arm_reset_during_handle_press")
    if abs(float(gripper[stage3_start - 1])) > 1.0e-6:
        reasons.append("gripper_not_commanded_closed_before_traversal")

    terminal_hold = ~moving & inactive & ~reset & robot_clear & actual_stable
    terminal_start = _first_sustained(terminal_hold, 50, start=stage3_start)
    if terminal_start is None:
        reasons.append("missing_50_frame_terminal_hold")
        stop = frames
    else:
        stop = terminal_start + 50
        if stop != frames:
            reasons.append("frames_after_terminal_hold")

    boundaries = {
        "approach": StageBoundary(
            approach_start, stage2_start, "fsm_approach_to_pregrasp"
        ),
        "handle_press": StageBoundary(
            stage2_start, stage3_start, "fsm_pregrasp_through_restore_gripper"
        ),
        "traversal": StageBoundary(
            stage3_start, stop, "fsm_align_panel_and_later"
        ),
    }
    phase = ["pre_roll"] * frames
    phase[approach_start:stage2_start] = ["approach"] * (stage2_start - approach_start)
    phase[stage2_start:stage3_start] = ["handle_press"] * (stage3_start - stage2_start)
    phase[stage3_start:stop] = ["traversal"] * (stop - stage3_start)
    if terminal_start is not None:
        phase[terminal_start:stop] = ["terminal_hold"] * (stop - terminal_start)
    return BoundaryResult(boundaries, tuple(phase), tuple(reasons))
