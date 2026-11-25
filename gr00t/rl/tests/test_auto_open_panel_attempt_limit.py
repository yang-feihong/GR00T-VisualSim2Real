"""Panel actions share one three-attempt budget, including the pull pry."""
import math

import pytest
import torch

from gr00t.rl.robot_control.motion_targets import PaddedPathBank
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.scripts.doorman_auto_open import Stage


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    with torch.device(request.param):
        yield request.param


def make_fsm(device, stage, push_visits, pry_visits, opened):
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage, fsm.device, fsm.pull_door = Stage, device, True
    n = len(push_visits)
    fsm.stage = torch.full((n,), int(stage), dtype=torch.int64)
    fsm.stage_steps = torch.zeros(n, dtype=torch.int32)
    fsm.stage_visit = torch.zeros((n, max(Stage) + 1), dtype=torch.int32)
    fsm.stage_visit[:, int(Stage.PUSH_PANEL_OPEN)] = torch.tensor(push_visits)
    fsm.stage_visit[:, int(Stage.PRY_DOOR_OPEN)] = torch.tensor(pry_visits)
    fsm.failure_code = torch.zeros(n, dtype=torch.int16)
    fsm.failure_from_stage = torch.zeros(n, dtype=torch.int16)
    is_open = torch.tensor(opened)
    fsm._doorway_open = lambda state, rows: is_open[rows]
    fsm.hinge_idx = 0
    return fsm


@pytest.mark.parametrize('pull', [False, True])
def test_third_completed_push_fails_but_third_success_and_active_push_survive(device, pull):
    # For pull, the first pry consumes one of the same three attempts.
    fsm = make_fsm(device, Stage.PUSH_PANEL_OPEN,
                   [1, 2, 3, 3, 2, 3] if not pull else [0, 1, 2, 2, 1, 2],
                   [int(pull)] * 6, [False, False, False, True, False, False])
    fsm.pull_door = pull
    fsm.push_comfort_reach_radius = torch.full((6,), .6)
    fsm.push_planned_stop_hinge = torch.full((6,), .5)
    fsm.through_goal_hinge = torch.full((6,), 1.5)
    fsm.push_command_hinge_angle = torch.zeros(6)
    state = {'ee_goal_cart_local': torch.tensor([[.61, 0., 0.]] * 4 + [[.3, 0., 0.]] * 2),
             'door_joint_position': torch.zeros(6, 1)}
    assert fsm.push_retract_requests(state).tolist() == [0, 1, 3]
    assert fsm.failure_code.tolist() == [0, 0, 23, 0, 0, 0]
    assert fsm.stage[2] == int(Stage.FAILURE)
    assert fsm.failure_from_stage[2] == int(Stage.PUSH_PANEL_OPEN)
    assert fsm.stage[5] == int(Stage.PUSH_PANEL_OPEN)  # Third action is still running.


def test_planned_arc_endpoint_also_ends_third_attempt(device):
    fsm = make_fsm(device, Stage.PUSH_PANEL_OPEN, [2], [1], [False])
    fsm.push_comfort_reach_radius = torch.tensor([.6])
    fsm.push_planned_stop_hinge = torch.tensor([.5])
    fsm.through_goal_hinge = torch.tensor([1.5])
    fsm.push_command_hinge_angle = torch.tensor([.5])
    state = {'ee_goal_cart_local': torch.tensor([[.3, 0., 0.]]),
             'door_joint_position': torch.tensor([[.5]])}
    assert fsm.push_retract_requests(state).tolist() == []
    assert fsm.failure_code.item() == 23


def test_pry_completion_obeys_shared_budget_without_overwriting_failure(device):
    fsm = make_fsm(device, Stage.PRY_DOOR_OPEN, [0, 1, 2, 2, 2], [1] * 5,
                   [False, False, False, True, False])
    fsm.terminal_stage = Stage.PASS_THROUGH_DOORWAY
    fsm.push_max_angular_speed = torch.full((5,), .5)
    fsm.push_overspeed_steps = torch.zeros(5, dtype=torch.int32)
    fsm.push_no_progress_steps = torch.zeros(5, dtype=torch.int32)
    fsm.push_start_hinge_angle = torch.full((5,), .1)
    fsm.push_last_progress_hinge = torch.full((5,), .1)
    fsm.push_command_hinge_angle = torch.full((5,), .1)
    fsm.push_comfort_reach_radius = torch.full((5,), .6)
    fsm.push_goal_hinge_angle = torch.full((5,), math.pi / 2)
    fsm.pull_open_end_hinge_angle = torch.full((5,), math.pi / 6)
    fsm.pull_open_path = PaddedPathBank(5, 256, device)
    fsm.pull_open_path.length[:] = 181
    fsm.ee_command_world = torch.zeros(5, 3)
    fsm.pull_finished_for_reposition = torch.zeros(5, dtype=torch.bool)
    fsm.record_acceptance = lambda *args, **kwargs: None
    state = {'door_joint_position': torch.full((5, 1), math.radians(31)),
             'door_joint_velocity': torch.zeros(5, 1),
             'ee_goal_cart_local': torch.tensor([[.61, 0., 0.]] * 4 + [[.3, 0., 0.]])}
    assert fsm.advance_pry_door_open(state).tolist() == [0, 1, 3]
    assert fsm.failure_code.tolist() == [0, 0, 23, 0, 0]
    assert fsm.stage[2] == int(Stage.FAILURE)
    assert fsm.stage[4] == int(Stage.PRY_DOOR_OPEN)


def coast_fixture(device, count=1):
    fsm=make_fsm(device,Stage.PUSH_PANEL_OPEN,[2]*count,[1]*count,[False]*count)
    fsm.dt=.02
    fsm.push_coast_waiting=torch.zeros(count,dtype=torch.bool)
    fsm.push_coast_ticks=torch.zeros(count,dtype=torch.int32)
    fsm.push_coast_stationary_steps=torch.zeros(count,dtype=torch.int32)
    fsm.push_coast_limit_steps=50
    fsm.push_comfort_reach_radius=torch.full((count,),.6)
    fsm.push_planned_stop_hinge=torch.full((count,),1.51)
    fsm.through_goal_hinge=torch.full((count,),1.51)
    fsm.push_command_hinge_angle=torch.full((count,),1.49)
    fsm._doorway_open=lambda state,rows:state['door_joint_position'][rows,0]>=1.51
    state={'ee_goal_cart_local':torch.tensor([[.601,0.,0.]]*count),
           'door_joint_position':torch.full((count,1),1.4837),
           'door_joint_velocity':torch.full((count,1),.3048)}
    return fsm,state


@pytest.mark.parametrize('pull',[False,True])
def test_last_moving_action_can_finish_without_fourth_action_or_new_ee_command(device,pull):
    fsm,state=coast_fixture(device)
    fsm.pull_door=pull
    if not pull:
        fsm.stage_visit[0,int(Stage.PRY_DOOR_OPEN)]=0
        fsm.stage_visit[0,int(Stage.PUSH_PANEL_OPEN)]=3
        state['door_joint_position'][:]=1.45
        fsm._doorway_open=lambda state,rows:state['door_joint_position'][rows,0]>=1.48
    visits=fsm.stage_visit.clone()
    fsm.ee_command_world=torch.tensor([[.3,.2,1.1]])
    fsm.ee_orientation_command=torch.tensor([[1.,0.,0.,0.]])
    fsm.q_closed=torch.zeros(1)
    fsm._base_hold_command=lambda *args:None
    sent=[]
    fsm.arm_pose_target=lambda rows,p,q,buffers:sent.append((p.clone(),q.clone()))
    fsm.gripper_target=lambda *args:None
    previous=fsm.ee_command_world.clone();orientation=fsm.ee_orientation_command.clone()
    command_angle=fsm.push_command_hinge_angle.clone()
    # Exact observed failure-state motion: current hinge is below the gap
    # target, but the third action is still moving the panel forward.
    assert fsm.push_retract_requests(state).tolist()==[]
    assert fsm.push_coast_waiting.item() and fsm.failure_code.item()==0
    state['ee_pos']=torch.tensor([[9.,9.,9.]])  # measured pose cannot re-anchor it
    for hinge in ((1.49,1.50) if pull else (1.46,1.47)):
        state['door_joint_position'][:]=hinge
        fsm.command_push_panel_open(state,torch.zeros(1),None)
        assert not len(fsm.push_retract_requests(state))
    for p,q in sent:
        torch.testing.assert_close(p,previous)
        torch.testing.assert_close(q,orientation)
    torch.testing.assert_close(fsm.push_command_hinge_angle,command_angle)
    torch.testing.assert_close(fsm.stage_visit,visits)
    state['door_joint_position'][:]=1.52
    assert fsm.push_retract_requests(state).tolist()==[0]
    assert fsm.failure_code.item()==0


def test_last_action_wait_is_bounded_and_stopped_panel_still_fails(device):
    fsm,state=coast_fixture(device)
    for _ in range(49):
        assert not len(fsm.push_retract_requests(state))
        assert fsm.failure_code.item()==0
    assert not len(fsm.push_retract_requests(state))
    assert fsm.failure_code.item()==23
    assert fsm.stage_visit[0,int(Stage.PUSH_PANEL_OPEN)].item()==2
    fsm,state=coast_fixture(device)
    assert not len(fsm.push_retract_requests(state))
    state['door_joint_velocity'].zero_()
    # Even if a gait oscillation brings the target back within comfort, the
    # existing action must settle or fail rather than resume pushing.
    state['ee_goal_cart_local'][:]=torch.tensor([.59,0.,0.])
    for _ in range(7):
        assert not len(fsm.push_retract_requests(state))
        assert fsm.failure_code.item()==0
    assert not len(fsm.push_retract_requests(state))
    assert fsm.failure_code.item()==23


def test_coast_never_extends_pry_or_stopped_action_budget(device):
    fsm,state=coast_fixture(device,3)
    fsm.stage[0]=int(Stage.PRY_DOOR_OPEN)
    state['door_joint_velocity'][1]=0.
    fsm.stage_visit[2,int(Stage.PUSH_PANEL_OPEN)]=1
    assert fsm._limit_panel_push_attempts(state,torch.arange(3)).tolist()==[2]
    assert fsm.failure_code.tolist()==[23,23,0]
    assert not fsm.push_coast_waiting.any()
