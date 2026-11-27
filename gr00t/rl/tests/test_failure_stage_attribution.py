"""A plan belongs to its consumer even when requested from a preceding stage."""
from enum import IntEnum
from types import SimpleNamespace
import json
import pytest
import torch
from gr00t.rl.robot_control.stages import (
    TensorStageLifecycle, StagePlanningEvents, planning_failure_scope,
)
from gr00t.rl.data_collection.progress import _write_stage_progress
from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator
from gr00t.rl.pick.stages import PickStage


class DoorStage(IntEnum):
    APPROACH_HANDLE = 1
    GRASP_HANDLE = 5
    RELEASE_HANDLE = 9
    STOW_ARM_AND_CLOSE_GRIPPER = 11
    STOW_ARM_AFTER_PULL = 23
    STOW_ARM_AFTER_PUSH = 15
    FAILURE = 19


class FSM(TensorStageLifecycle):
    def __init__(self, stage_enum, stages):
        self.Stage = stage_enum
        self.stage = torch.tensor(stages)
        self.stage_steps = torch.zeros_like(self.stage)
        self.stage_limits = torch.zeros(30, dtype=torch.long)
        self.failure_code = torch.zeros_like(self.stage)
        self.failure_from_stage = torch.zeros_like(self.stage)


def test_door_grasp_rejection_does_not_fail_approach_and_journal_preserves_request():
    fsm = FSM(DoorStage, [1, 1])
    planner = TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.plan_grasp = lambda f, s, rows: f.fail(rows[:1], 47)
    planner.execute_plan('plan_grasp', fsm, {}, torch.tensor([0, 1]))
    assert fsm.failure_from_stage.tolist() == [5, 0]
    assert fsm.failure_detected_stage.tolist() == [1, 0]
    assert fsm.failure_is_planning.tolist() == [True, False]
    assert fsm.stage.tolist() == [19, 1]
    record = planner.planning_journal.episodes(2)[0][0]
    assert (record['stage'], record['request_stage'], record['target_stage']) == (
        'APPROACH_HANDLE', 'APPROACH_HANDLE', 'GRASP_HANDLE')
    # The scope must end; a later execution failure belongs to the live stage.
    fsm.fail(torch.tensor([1]), 101)
    assert fsm.failure_from_stage.tolist() == [5, 1]
    assert fsm.failure_is_planning.tolist() == [True, False]


@pytest.mark.parametrize('request_stage,target', [(9, 11), (23, 23), (15, 15)])
def test_restore_consumer_is_independent_of_request_stage(request_stage, target):
    fsm = FSM(DoorStage, [request_stage])
    planner = TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.plan_restore = lambda f, s, rows: f.fail(rows, 44)
    planner.execute_plan('plan_restore', fsm, {}, torch.tensor([0]))
    assert fsm.failure_from_stage.item() == target
    assert fsm.failure_detected_stage.item() == request_stage


@pytest.mark.parametrize('method,source,target', [
    ('plan_approach', PickStage.LIFT_OBJECT, PickStage.APPROACH_OBJECT),
    ('plan_move_to_grasp', PickStage.APPROACH_OBJECT, PickStage.MOVE_TO_GRASP),
    ('plan_axial_insert', PickStage.MOVE_TO_GRASP, PickStage.AXIAL_INSERT),
    ('begin_external_close', PickStage.AXIAL_INSERT, PickStage.GRASP_OBJECT),
    ('plan_lift', PickStage.GRASP_OBJECT, PickStage.LIFT_OBJECT),
])
def test_pick_planning_consumers(method, source, target):
    fsm = FSM(PickStage, [source])
    planner = TensorPickPlanningCoordinator.__new__(TensorPickPlanningCoordinator)
    setattr(planner, method, lambda f, s, rows: f.fail(rows, 17))
    planner.execute_plan(method, fsm, {}, torch.tensor([0]))
    assert fsm.failure_from_stage.item() == int(target)
    assert fsm.failure_detected_stage.item() == int(source)


def test_live_initialization_and_approach_planning_are_distinct(tmp_path):
    fsm = FSM(DoorStage, [1, 1])
    fsm.initialization_failure_codes = (60,)
    fsm.fail(torch.tensor([0]), 60)
    with planning_failure_scope(fsm, fsm.stage.new_full((2,), 1)):
        fsm.fail(torch.tensor([1]), 56)
    _write_stage_progress(tmp_path, DoorStage, fsm, 0, 0.)
    failures = json.loads((tmp_path/'failures_live.json').read_text())['failures']
    assert [(f['failure_stage'], f['failure_phase']) for f in failures] == [
        ('INITIALIZATION', 'initialization'), ('APPROACH_HANDLE', 'planning')]


def test_scope_restored_after_exception():
    fsm = FSM(DoorStage, [1])
    with pytest.raises(RuntimeError):
        with planning_failure_scope(fsm, fsm.stage.new_full((1,), 5)):
            raise RuntimeError('interrupted planner')
    fsm.fail(torch.tensor([0]), 101)
    assert fsm.failure_from_stage.item() == 1
    assert not fsm.failure_is_planning.item()
