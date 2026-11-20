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
