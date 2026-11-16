"""Release centers actual handle and open-jaw height intervals before withdrawing."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control.motion_targets import PaddedPathBank
from gr00t.rl.auto_open.tensor_fsm import TensorDoorFSM
from gr00t.rl.auto_open.control import release_handle_target_gpu


@pytest.fixture(params=['cpu', 'cuda'])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    return torch.device(request.param)


def test_release_centers_full_height_intervals_without_changing_xy(device):
    current = torch.tensor([[4., 5., .7], [8., 9., 1.3]], device=device)
    handle = torch.tensor([[.89, .91], [1.10, 1.14]], device=device)
    # Lower tip upper edge=-30mm, upper tip lower edge=20mm.
    tips = torch.zeros((2, 2, 2, 3), device=device)
    tips[:, 0, :, 2] = torch.tensor([-.04, -.03], device=device)
    tips[:, 1, :, 2] = torch.tensor([.02, .04], device=device)
    target = release_handle_target_gpu(current, handle, tips)
    torch.testing.assert_close(target[:, 2], handle.mean(-1) + .005)
    torch.testing.assert_close(target[:, :2], current[:, :2])
    lower_gap = handle[:, 0] - (target[:, 2] - .03)
    upper_gap = target[:, 2] + .02 - handle[:, 1]
    torch.testing.assert_close(lower_gap, upper_gap)
    # Jaw ordering and different batch composition cannot alter the result.
    swapped = release_handle_target_gpu(current.flip(0), handle.flip(0), tips.flip((0, 1)))
    torch.testing.assert_close(swapped.flip(0), target, atol=0, rtol=0)
    shift = current.new_tensor([1000., -2000., 3.])
    shifted = release_handle_target_gpu(current + shift, handle + shift[2], tips)
    torch.testing.assert_close(shifted, target + shift)


@pytest.mark.parametrize("device", ['cpu'])
def test_exact_handle_height_uses_rotated_collision_vertices(device):
    from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces
    from gr00t.rl.robot_control.motion_math import _axis_angle_quat
    lever = LeverSurfaces.__new__(LeverSurfaces)
    lever.root_target_indices = torch.tensor([1, 0], device=device)
    lever.height_vertices = torch.tensor([[[0., 0., -.01], [.03, 0., .02]],
                                          [[-.04, 0., -.02], [.05, 0., .01]]], device=device, dtype=torch.float64)
    lever.height_vertex_mask = torch.ones((2, 2), device=device, dtype=torch.bool)
    lever.pose = torch.zeros((2, 7), device=device, dtype=torch.float64)
    lever.pose[:, 2] = torch.tensor([.9, 1.1], device=device)
    lever.pose[:, 3:7] = _axis_angle_quat(torch.tensor([[0., 1., 0.]], device=device).double().expand(2, -1),
                                                   torch.tensor([0., torch.pi / 2], device=device).double())
    bounds = lever.world_height_bounds(torch.tensor([0, 1], device=device))
    torch.testing.assert_close(bounds, torch.tensor([[.88, .91], [1.07, 1.1]], device=device, dtype=torch.float64))


def test_release_requires_completed_path_and_ten_frames_at_restored_height(device):
    fsm = TensorDoorFSM.__new__(TensorDoorFSM)
    fsm.device = device
    fsm.Stage = SimpleNamespace(RELEASE_HANDLE=1)
    fsm.mask = lambda stage: torch.ones(2, dtype=torch.bool, device=device)
    fsm.q_open = torch.full((2,), -1., device=device)
    fsm.stage_steps = torch.ones(2, dtype=torch.int32, device=device)
    fsm.release_stable_steps = torch.zeros(2, dtype=torch.int32, device=device)
    fsm.release_open_target_world = torch.tensor([[0., 0., .8], [0., 0., .9]], device=device)
    fsm.release_open_path = PaddedPathBank(2, 36, device)
    fsm.release_open_path.length[:] = 36
    fsm._release_blocking_handle_contacts = lambda *_: torch.zeros((2, 2), dtype=torch.bool, device=device)
    observations = []
    fsm.record_acceptance = lambda stage, rows, conditions, **kwargs: observations.append(conditions)
    state = {'gripper_position': torch.full((2, 1), -1., device=device),
             'ee_pos': fsm.release_open_target_world.clone()}
    for _ in range(12):
        assert not fsm.advance_release_handle(state).numel()
    fsm.release_open_path.index[:] = 35
    state['ee_pos'][0, 2] -= .015
    for _ in range(9):
        assert not fsm.advance_release_handle(state).numel()
    assert fsm.advance_release_handle(state).tolist() == [1]
    assert not observations[-1]['release_height_error_m'][0][0]
    state['ee_pos'][0, 2] = .8
    for _ in range(9):
        assert 0 not in fsm.advance_release_handle(state).tolist()
    state['ee_pos'][0, 2] += .007
    fsm.advance_release_handle(state)
    assert fsm.release_stable_steps[0] == 0
    state['ee_pos'][0, 2] = .805
    for _ in range(9):
        assert 0 not in fsm.advance_release_handle(state).tolist()
    assert 0 in fsm.advance_release_handle(state).tolist()
