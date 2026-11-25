"""Tasks change stage definitions, not the execution or planning event protocol."""

import pytest
import torch

from gr00t.rl.robot_control.stages import (
    StagePlanningEvents,
    StageSpec,
    TensorStageLifecycle,
    validate_stage_graph,
)
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
from gr00t.rl.pick.stages import stage_definitions
from gr00t.rl.pick.tensor_fsm import TensorPickFSM
from gr00t.rl.pick.tensor_planning import TensorPickPlanningCoordinator


@pytest.mark.parametrize("basket", [False, True])
def test_pick_graphs_have_the_existing_stage_specs_and_closed_control_contracts(basket):
    stage, specs, interfaces = stage_definitions(basket=basket)
    assert set(specs) == set(stage) == set(interfaces)
    assert all(isinstance(spec, StageSpec) for spec in specs.values())
    assert specs[stage.LIFT_OBJECT].successors == ((stage.SUCCESS,stage.MOVE_TO_GRASP) if basket else (stage.SUCCESS,stage.MOVE_TO_GRASP,stage.APPROACH_OBJECT))
    missing = dict(interfaces)
    del missing[stage.GRASP_OBJECT]
    with pytest.raises(ValueError, match="Every stage"):
        validate_stage_graph(stage, specs, missing)


def test_tasks_share_lifecycle_and_event_dispatch_implementations():
    assert TensorDoorFSM.fail is TensorPickFSM.fail is TensorStageLifecycle.fail
    assert TensorDoorFSM.transition is TensorStageLifecycle.transition
    assert TensorPlanningCoordinator.plan_events is StagePlanningEvents.plan_events
    assert TensorPickPlanningCoordinator.plan_events is StagePlanningEvents.plan_events
    assert not hasattr(TensorPickPlanningCoordinator, "resolve")


def test_planning_events_fail_on_unknown_labels_and_ignore_empty_stage_entries():
    planner = StagePlanningEvents()
    planner.planning_events = {"grasp_plan": "plan_grasp"}
    calls = []
    planner.plan_grasp = lambda *args: calls.append(args)
    planner.plan_events(None, {}, {"grasp_plan": torch.empty(0, dtype=torch.long)})
    assert not calls
    from types import SimpleNamespace
    from gr00t.rl.pick.stages import PickStage
    fsm = SimpleNamespace(stage=torch.full((4,),int(PickStage.GRASP_OBJECT)),Stage=PickStage)
    planner.plan_events(fsm, {}, {"grasp_plan": torch.tensor([1, 3])})
    assert calls[0][-1].tolist() == [1, 3]
    with pytest.raises(ValueError, match="Unregistered"):
        planner.plan_events(None, {}, {"new_private_request_protocol": torch.tensor([0])})


def test_decisions_preserve_exact_scene_and_limiter_inputs_before_planner_mutation():
    from types import SimpleNamespace
    from gr00t.rl.pick.stages import PickStage
    env = SimpleNamespace(
        arm_joint_safety_targets=torch.arange(48).reshape(8,6).float(),
        teleop_arm_joint_limited_targets=torch.zeros(8,6),
        teleop_arm_joint_control_mask=torch.ones(8,dtype=torch.bool),
        _arm_pos_targets_for_step=torch.ones(8,6),
        arm_joint_ids=torch.arange(6), dof_pos_limits=torch.ones(6,2),
        teleop_arm_joint_speed_limits=torch.arange(1,7).float(),
        arm_joint_target_speed_limit=3., dt=.02)
    fsm = SimpleNamespace(env=env, stage=torch.full((8,),int(PickStage.GRASP_OBJECT)),
        Stage=PickStage, recording_frame=17)
    bodies = torch.arange(8*3*13).reshape(8,3,13).float()
    state = {'door_body_state_w': bodies.clone()}
    rows = torch.tensor([0,2,3,4,6,7])  # Six owners must not scalarize shared joint arrays.
    planner = StagePlanningEvents()
    def plan(fsm, state, rows):
        state['door_body_state_w'].add_(10000)
        fsm.env.arm_joint_safety_targets.add_(10000)
    planner.plan = plan
    planner.execute_plan('plan',fsm,state,rows)
    episodes = planner.planning_journal.episodes(8)
    for owner in rows.tolist():
        inputs = episodes[owner][0]['inputs']
        assert (inputs['door_body_state_w']==bodies[owner].numpy()).all()
        assert inputs['arm_actuator']['arm_joint_safety_targets'].tolist()==list(range(6*owner,6*owner+6))
        assert inputs['arm_actuator']['arm_joint_ids'].tolist()==list(range(6))
        assert inputs['arm_actuator']['teleop_arm_joint_speed_limits'].tolist()==list(range(1,7))
    assert not episodes[1] and not episodes[5]
