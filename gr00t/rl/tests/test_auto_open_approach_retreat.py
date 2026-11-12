import math

import pytest
import torch

from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory, wrapped_angle
from gr00t.rl.auto_open.base_trajectory import approach_retreat_waypoints
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.scripts.doorman_auto_open import Stage


DEVICES = ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("normal_xy", [(1., 0.), (-1., 0.), (0., 1.)])
def test_retreat_preserves_yaw_and_reaches_endpoint_wall_depth(device, normal_xy):
    normal = torch.tensor([normal_xy], device=device)
    tangent = torch.stack((-normal[:, 1], normal[:, 0]), -1)
    start_xy = .2 * normal + 1.3 * tangent
    start = torch.cat((start_xy, torch.tensor([[2.1]], device=device)), -1)
    finish_xy = .9 * normal - .3 * tangent
    finish_yaw = torch.tensor([-.7], device=device)
    route, needs_retreat = approach_retreat_waypoints(start, finish_xy, finish_yaw, normal)
    assert needs_retreat.all()
    torch.testing.assert_close(route[:, 0, 2], start[:, 2])
    torch.testing.assert_close(((route[:, 0, :2] - finish_xy) * normal).sum(-1),
                               torch.zeros(1, device=device), atol=1e-6, rtol=0)
    torch.testing.assert_close(((route[:, 0, :2] - start_xy) * tangent).sum(-1),
                               torch.zeros(1, device=device), atol=1e-6, rtol=0)
    bank = BasePoseTrajectory(1, device)
    rows = torch.tensor([0], device=device)
    bank.install(rows, start, route, .02)
    prefix = int(bank.first_segment_end[0])
    end = int(bank.length[0])
    poses = bank.poses[0, :end]
    torch.testing.assert_close(poses[:prefix + 1, 2], start[0, 2].expand(prefix + 1))
    torch.testing.assert_close(poses[-1], route[0, -1])
    assert torch.linalg.vector_norm(torch.diff(poses[:, :2], dim=0), dim=-1).max() <= .005001
    assert wrapped_angle(torch.diff(poses[:, 2])).abs().max() <= .008001
    bank.index[:] = prefix
    _, _, complete = bank.sample(rows)
    assert not complete.any()
    assert bank.index.item() == prefix + 1


@pytest.mark.parametrize("device", DEVICES)
def test_approach_only_routes_near_starts_and_accepts_final_point(device):
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.Stage, fsm.device, fsm.dt = Stage, device, .02
    fsm.stage = torch.full((3,), int(Stage.APPROACH_HANDLE), device=device)
    fsm.station_xy = torch.tensor([[.9, -.3]] * 3, device=device)
    fsm.station_yaw = torch.full((3,), math.pi, device=device)
    fsm.nominal_station_xy = fsm.station_xy.clone()
    fsm.nominal_station_yaw = fsm.station_yaw.clone()
    fsm.door_normal = torch.tensor([[1., 0., 0.]] * 3, device=device)
    fsm.approach_trajectory = BasePoseTrajectory(3, device)
    fsm.approach_trajectory_initialized = torch.zeros(3, dtype=torch.bool, device=device)
    fsm.initial_arm_joint_target = torch.ones(3, 6, device=device)
    fsm.default_ee_goal_local = torch.zeros(3, 3, device=device)
    fsm.initial_ee_orientation = torch.zeros(3, 4, device=device)
    fsm.q_closed = torch.zeros(3, device=device)
    fsm.pending_station_distance = torch.zeros(3, device=device)
    fsm.pending_yaw_error = torch.zeros(3, device=device)
    calls = []

    def track(state, rows, xy, yaw, acceptance_xy, acceptance_yaw, **kwargs):
        calls.append((xy.clone(), yaw.clone(), kwargs['arrival_enabled'].clone()))
        torch.testing.assert_close(acceptance_xy, fsm.nominal_station_xy)
        torch.testing.assert_close(acceptance_yaw, fsm.nominal_station_yaw)
        return torch.zeros(3, 3, device=device), torch.ones(3, device=device), torch.zeros(3, device=device)

    fsm._track_station = track
    fsm.arm_joint_target = lambda *args, **kwargs: None
    fsm.gripper_target = lambda *args, **kwargs: None
    root = torch.zeros(3, 13, device=device)
    root[:, :2] = torch.tensor([[.2, 1.3], [1.5, 1.3], [.9, 1.3]], device=device)
    root[:, 3] = 1.
    state = {'root_states': root}
    fsm.command_approach_handle(state, None)
    assert fsm.approach_trajectory_initialized.all()
    assert (fsm.approach_trajectory.length > 0).tolist() == [True, False, False]
    torch.testing.assert_close(calls[-1][0][1:], fsm.station_xy[1:])
    torch.testing.assert_close(calls[-1][1][1:], fsm.station_yaw[1:])
    assert calls[-1][2].tolist() == [False, True, True]
    length = fsm.approach_trajectory.length.clone()
    fsm.approach_trajectory.index[0] = fsm.approach_trajectory.first_segment_end[0]
    fsm.command_approach_handle(state, None)
    assert not calls[-1][2][0]
    torch.testing.assert_close(fsm.approach_trajectory.length, length)
    fsm.approach_trajectory.index[0] = length[0] - 1
    fsm.command_approach_handle(state, None)
    assert calls[-1][2].all()
    torch.testing.assert_close(calls[-1][0], fsm.station_xy)
    torch.testing.assert_close(calls[-1][1], fsm.station_yaw)
    assert (fsm.stage == int(Stage.APPROACH_HANDLE)).all()
