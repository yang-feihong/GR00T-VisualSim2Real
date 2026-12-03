"""Command continuity and inherited IK residuals at EE stage boundaries."""
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control.ee_commands import prepare_ee_command_path
from gr00t.rl.robot_control.motion_targets import PaddedPathBank
from gr00t.rl.robot_control.path_acceptance import prefix_weight

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


@pytest.mark.parametrize('device', DEVICES)
def test_connector_preserves_endpoint_holds_and_antipodal_rotation(device):
    p = torch.tensor([[[.015, 0., 0.], [.015, 0., 0.], [.021, 0., 0.]]], device=device)
    q = torch.tensor([[[1., 0., 0., 0.], [-1., 0., 0., 0.],
                       [.995004165, 0., 0., .099833417]]], device=device)
    start = torch.zeros(1, 3, device=device)
    sq = q[:, 0]
    pp, qq, nn, valid = prepare_ee_command_path(
        p, q, torch.tensor([3], device=device), start, sq, capacity=64)
    assert valid.all()
    n = int(nn[0])
    torch.testing.assert_close(pp[:, 0], start, rtol=0, atol=0)
    torch.testing.assert_close(qq[:, 0], sq, rtol=0, atol=0)
    torch.testing.assert_close(pp[0, n-1], p[0, -1])
    assert ((pp[:, 1:n]-pp[:, :n-1]).norm(dim=-1) <= .00300001).all()
    a, b = qq[:, 1:n].double(), qq[:, :n-1].double()
    a, b = a/a.norm(dim=-1, keepdim=True), b/b.norm(dim=-1, keepdim=True)
    angles = 4*torch.asin(torch.minimum((a-b).norm(dim=-1), (a+b).norm(dim=-1))/2)
    assert (angles <= .0250001).all()
    # A deliberately stationary source tick is retained.
    assert ((pp[0, 1:n] == pp[0, :n-1]).all(-1)).any()


@pytest.mark.parametrize('device', DEVICES)
def test_stationary_inherited_command_and_explicit_overflow(device):
    p = torch.zeros(2, 4, 3, device=device)
    p[1, :, 0] = 1.
    q = torch.tensor([1., 0., 0., 0.], device=device).expand(2, 4, 4)
    pp, _, nn, valid = prepare_ee_command_path(p, q, torch.tensor([4, 4], device=device),
        torch.zeros(2, 3, device=device), q[:, 0], capacity=16)
    assert valid.tolist() == [True, False]
    assert nn[0] == 4
    assert (pp[0] == 0).all()
    assert (prefix_weight(pp[:1], q[:1, :1].expand(1, 16, 4)) == 1).all()


def planner_inputs(device):
    from gr00t.rl.scripts.doorman_auto_open import Stage
    bank = PaddedPathBank(1, 128, device)
    p = torch.zeros(1, 31, 3, device=device)
    p[0, :, 0] = torch.linspace(0., .06, 31, device=device)
    q = torch.tensor([1., 0., 0., 0.], device=device).expand(1, 31, 4)
    bank.install_tensor(torch.tensor([0], device=device), p, q,
                        torch.tensor([31], device=device))
    failures = []
    fsm = SimpleNamespace(device=device, env=None, Stage=Stage,
        stage=torch.tensor([int(Stage.PRESS_HANDLE)], device=device),
        turn_path=bank, release_restore_path=bank,
        fail=lambda rows, code: failures.extend(rows.tolist()), record_acceptance=lambda *a, **k: None)
    state = dict(ee_pos=p[:, 0]+.02, ee_orn=q[:, 0],
                 ee_goal_cart_world=p[:, 0], ee_goal_orn_quat_world=q[:, 0])
    return fsm, state, p, q, failures


def inverse_with_inherited_error(fsm, state, rows, p, q, lengths):
    owner, sample = torch.where(torch.arange(p.shape[1], device=p.device)[None] < lengths[:, None])
    error = torch.zeros(len(owner), 3, device=p.device)
    error[:, 0] = .004 + .010*prefix_weight(p, q)[owner, sample]
    return SimpleNamespace(
        # A visibly different solved FK must never replace command references.
        command_position_world=p[owner, sample]+.02,
        command_orientation_world_wxyz=-q[owner, sample],
        position_error=error, orientation_error=torch.zeros_like(error),
        arm_joint_positions=torch.zeros(len(owner), 6, device=p.device)), owner, sample


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('kind', ['handle', 'restore'])
def test_ik_is_read_only_and_unreachable_start_inherits_shared_allowance(device, kind):
    from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
    from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin
    fsm, state, p, q, failures = planner_inputs(device)
    planner = TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.Stage = fsm.Stage
    planner.stats = dict(batches=0, requests=0, errors=0, labels={})
    planner.path_diagnostics = []
    planner._inverse_pose_bank = inverse_with_inherited_error
    planner._retract_route_clear = lambda state, rows, p, q, n: torch.ones_like(rows, dtype=torch.bool)
    rows = torch.tensor([0], device=device)
    if kind == 'handle':
        planner.plan_pose_path(fsm, state, rows)
    else:
        GPUStagePlanningMixin._stage_path(planner, fsm, state, rows,
            'release_restore_path', 'restore', p[:, -1], q[:, -1],
            samples=(p, q, torch.tensor([31], device=device)), inverse_tolerance_m=.004)
    assert failures == []
    n = int(fsm.turn_path.length[0])
    actual = fsm.turn_path.positions[:, :n]
    torch.testing.assert_close(actual[:, 0], state['ee_goal_cart_world'], rtol=0, atol=0)
    torch.testing.assert_close(actual[:, -1], p[:, -1])
    assert ((actual[:, 1:]-actual[:, :-1]).norm(dim=-1) <= .00300001).all()
    assert actual[:, :, 1:].abs().max() == 0
    assert fsm.turn_path.orientations[0, 0, 0] == 1
