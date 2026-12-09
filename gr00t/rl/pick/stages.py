"""Pick task graphs using the same StageSpec and execution contracts as doors."""

from enum import IntEnum

from gr00t.rl.robot_control.stage_interfaces import ArmMode, BaseMode, GoalSource, StageInterface
from gr00t.rl.robot_control.stages import StageSpec, validate_stage_graph


class PickStage(IntEnum):
    APPROACH_OBJECT = 1
    MOVE_TO_GRASP = 2
    GRASP_OBJECT = 3
    LIFT_OBJECT = 4
    SUCCESS = 7
    FAILURE = 8
    AXIAL_INSERT = 14
    PREPARE_BASKET = 16
    TRANSFER_PRESET = 17
    MOVE_TO_PLACE = 18
    RELEASE_OBJECT = 19
    CLOSE_AFTER_PLACE = 20
    RETURN_MIDDLE = 21
    RETRACT_AFTER_PLACE = 22
    CLEAR_FOR_RESET = 23


def stage_definitions(*, basket, place=False, start_held=False):
    S = PickStage
    specs = {
        S.APPROACH_OBJECT: StageSpec(
            "follow base approach while retaining the held object" if start_held
            else "follow base approach and aimed-camera EE trajectories",
            "base reaches the placement station, stable with object retained" if start_held
            else "base reaches the approach station and is stable",
            1500,
            (S.MOVE_TO_PLACE if start_held else S.PREPARE_BASKET if place and basket else S.MOVE_TO_GRASP,),
        ),
        S.MOVE_TO_GRASP: StageSpec(
            "follow the pregrasp path with jaws closed",
            "actual EE stable at the pregrasp pose",
            700,
            (S.AXIAL_INSERT, S.MOVE_TO_GRASP, S.LIFT_OBJECT),
        ),
        S.AXIAL_INSERT: StageSpec(
            "open jaws, follow the fixed horizontal/vertical insertion line with axial and lateral feedback",
            "reach or pass the insertion endpoint, stop after persistently blocked progress, or meet the target AF-corridor closing condition",
            700,
            (S.GRASP_OBJECT, S.LIFT_OBJECT),
        ),
        S.GRASP_OBJECT: StageSpec(
            "close gradually with lateral contact relief",
            "recent opposed 1N contacts and stable control-rate jaw speed",
            400,
            (S.LIFT_OBJECT,),
        ),
        S.LIFT_OBJECT: StageSpec(
            "hold base and lift along a continuous EE trajectory, then retain the grasp",
            "target contacts a jaw and clears its original support for 50 frames; retry an empty grasp only after lift arrival",
            700,
            ((S.TRANSFER_PRESET if place else S.SUCCESS), S.MOVE_TO_GRASP)
            + (() if basket else (S.APPROACH_OBJECT,)),
        ),
        S.SUCCESS: StageSpec("stop base and retain object", "terminal success", None, ()),
        S.FAILURE: StageSpec("stop base", "terminal failure", None, ()),
    }
    transfer_specs = {
        S.PREPARE_BASKET: StageSpec(
            "move to back preset with closed jaws",
            "measured joints stable at back preset",
            1500,
            (S.MOVE_TO_GRASP,),
        ),
        S.TRANSFER_PRESET: StageSpec(
            "carry object along a checked preset trajectory",
            "preset reached with object retained",
            1500,
            (S.MOVE_TO_PLACE, S.LIFT_OBJECT),
        ),
        S.MOVE_TO_PLACE: StageSpec(
            "prepare placement pose with carried-object collision checks",
            "stable at release pose with object retained",
            1500,
            (S.RELEASE_OBJECT,) if start_held else (S.RELEASE_OBJECT, S.LIFT_OBJECT),
        ),
        S.RELEASE_OBJECT: StageSpec(
            "open jaws and wait for physical support",
            "object stable on the intended destination",
            700,
            (S.RETRACT_AFTER_PLACE, S.CLOSE_AFTER_PLACE),
        ),
        S.RETRACT_AFTER_PLACE: StageSpec(
            "keep jaws open and withdraw from the settled object",
            "withdrawal complete with safe closing clearance and object supported",
            700,
            (S.CLOSE_AFTER_PLACE,),
        ),
        S.CLEAR_FOR_RESET: StageSpec(
            "hold arm joints; retreat the base only when the reset sweep needs it",
            "base stopped at a checked reset station with object supported",
            1500,
            (S.RETURN_MIDDLE,),
        ),
        S.CLOSE_AFTER_PLACE: StageSpec(
            "close empty gripper",
            "jaws closed and placed object supported",
            300,
            (S.CLEAR_FOR_RESET,),
        ),
        S.RETURN_MIDDLE: StageSpec(
            "return to middle preset",
            "middle preset reached and object remains supported",
            1500,
            (S.SUCCESS,),
        ),
    }
    # Keep the complete enum/interface contract even in pick-only mode. The
    # original entry and lift-success edges make placement stages unreachable there.
    specs.update(transfer_specs)
    paths = {
        S.APPROACH_OBJECT,
        S.MOVE_TO_GRASP,
        S.AXIAL_INSERT,
        S.LIFT_OBJECT,
        S.PREPARE_BASKET,
        S.TRANSFER_PRESET,
        S.MOVE_TO_PLACE,
        S.RETURN_MIDDLE,
        S.RETRACT_AFTER_PLACE,
    }
    interfaces = {
        stage: StageInterface(
            BaseMode.TRAJECTORY
            if (stage == S.APPROACH_OBJECT and (not basket or place)) or stage == S.CLEAR_FOR_RESET
            else BaseMode.STOP,
            None
            if stage == S.FAILURE
            else ArmMode.JOINT
            if stage in (S.PREPARE_BASKET, S.TRANSFER_PRESET, S.RETURN_MIDDLE, S.CLEAR_FOR_RESET)
            or (start_held and stage == S.APPROACH_OBJECT)
            else ArmMode.TRAJECTORY
            if stage in paths
            else ArmMode.TARGET,
            GoalSource.CANDIDATES
            if stage in (S.APPROACH_OBJECT, S.MOVE_TO_GRASP, S.LIFT_OBJECT)
            else GoalSource.DIRECT,
        )
        for stage in S
    }
    validate_stage_graph(S, specs, interfaces)
    return S, specs, interfaces


def configure_debug_terminal(fsm, requested, *, debug):
    """Allow debug to stop after accepted pregrasp or accepted bilateral grasp."""
    from dataclasses import replace

    requested = requested or "SUCCESS"
    if requested == "PASS_THROUGH_DOORWAY":
        requested = "SUCCESS"  # Shared CLI default for callers that omit the pick terminal.
    if requested == "SUCCESS":
        return requested
    if not debug or requested not in ("MOVE_TO_GRASP", "GRASP_OBJECT"):
        raise ValueError("Partial pick execution requires debug MOVE_TO_GRASP or GRASP_OBJECT")
    source = getattr(fsm.Stage, requested)
    spec = fsm.stage_specs[source]
    fsm.stage_specs[source] = replace(spec, successors=(fsm.Stage.SUCCESS, *spec.successors[1:]))
    return requested
