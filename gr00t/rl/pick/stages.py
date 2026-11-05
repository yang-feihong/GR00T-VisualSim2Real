"""Pick task graphs using the same StageSpec and execution contracts as doors."""

from enum import IntEnum

from gr00t.rl.auto_open.stage_interfaces import ArmMode, BaseMode, GoalSource, StageInterface
from gr00t.rl.auto_open.stages import StageSpec, validate_stage_graph


class PickStage(IntEnum):
    APPROACH_OBJECT = 1
    MOVE_TO_GRASP = 2
    GRASP_OBJECT = 3
    LIFT_OBJECT = 4
    VERIFY_RETENTION = 6
    SUCCESS = 7
    FAILURE = 8
    AXIAL_INSERT = 14
    RECOVER_DROPPED_OBJECT = 15


def stage_definitions(*, basket):
    S = PickStage
    specs = {
        S.APPROACH_OBJECT: StageSpec(
            "follow base approach and aimed-camera EE trajectories",
            "base reaches the approach station and is stable",
            1500,
            (S.MOVE_TO_GRASP,),
        ),
        S.MOVE_TO_GRASP: StageSpec(
            "follow the pregrasp path with jaws closed",
            "actual EE stable at the pregrasp pose",
            700,
            (S.AXIAL_INSERT, S.MOVE_TO_GRASP),
        ),
        S.AXIAL_INSERT: StageSpec(
            "open jaws, align laterally, then extend along the tool axis",
            "actual EE stable at the insertion endpoint",
            700,
            (S.GRASP_OBJECT,),
        ),
        S.GRASP_OBJECT: StageSpec(
            "close gradually with lateral contact relief",
            "recent opposed 1N contacts and stable control-rate jaw speed",
            1200,
            (S.LIFT_OBJECT,),
        ),
        S.LIFT_OBJECT: StageSpec(
            "hold base and lift along a continuous EE trajectory",
            "stable EE at lift goal, object retained above required height",
            700,
            (S.VERIFY_RETENTION, S.RECOVER_DROPPED_OBJECT),
        ),
        S.VERIFY_RETENTION: StageSpec(
            "hold base and grasped object",
            "bilateral grasp and lifted object remain stable for 50 frames",
            700,
            (S.SUCCESS, S.RECOVER_DROPPED_OBJECT),
        ),
        S.RECOVER_DROPPED_OBJECT: StageSpec(
            "open jaws and raise EE from the last command; wait for the fallen object to settle",
            "EE above ground by 30cm and object stable before a complete restart",
            1500,
            (S.MOVE_TO_GRASP if basket else S.APPROACH_OBJECT,),
        ),
        S.SUCCESS: StageSpec("stop base and retain object", "terminal success", None, ()),
        S.FAILURE: StageSpec("stop base", "terminal failure", None, ()),
    }
    paths = {
        S.APPROACH_OBJECT,
        S.MOVE_TO_GRASP,
        S.AXIAL_INSERT,
        S.LIFT_OBJECT,
        S.RECOVER_DROPPED_OBJECT,
    }
    interfaces = {
        stage: StageInterface(
            BaseMode.TRAJECTORY if stage == S.APPROACH_OBJECT and not basket else BaseMode.TARGET,
            None
            if stage == S.FAILURE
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
