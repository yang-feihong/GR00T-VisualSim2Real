import pytest
import torch

from gr00t.rl.third_party.visual_wholebody_lowlevel.legged_gym.envs.manip_loco.gripper_control import (
    advance_gripper_actuator_targets,
)


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
)])
@pytest.mark.parametrize("dt", [0.005, 0.02, 0.04])
def test_directional_contact_speed_limits(device, dt):
    previous = torch.full((8, 1), -0.6, device=device)
    desired = torch.tensor([[-0.4]] * 3 + [[-0.8]] * 3 + [[-0.6], [-0.599]], device=device)
    original = desired.clone()
    forces = torch.tensor([[0., 0.], [2., 0.], [2., 3.]] * 2 + [[2., 3.], [0., 0.]], device=device)
    target, blocked = advance_gripper_actuator_targets(
        desired, previous, previous, torch.ones(8, dtype=torch.bool, device=device),
        forces, dt=dt,
    )
    expected_step = torch.tensor([[dt], [0.5 * dt], [0.], [-dt], [-dt], [-dt], [0.], [0.001]], device=device)
    torch.testing.assert_close(target, previous + expected_step)
    torch.testing.assert_close(desired, original)
    assert blocked.tolist() == [False, False, True, False, False, False, False, False]


def test_contact_changes_apply_immediately_without_hold_latch():
    previous = torch.tensor([[-0.6]])
    desired = torch.tensor([[-0.3]])
    held = torch.tensor([False])
    for forces, step in [([[2., 2.]], 0.), ([[2., 0.]], .01), ([[0., 0.]], .02)]:
        target, held = advance_gripper_actuator_targets(
            desired, previous, previous, held, torch.tensor(forces), dt=.02,
        )
        torch.testing.assert_close(target, previous + step)
        previous = target


def test_per_environment_threshold_and_opening_despite_bilateral_contact():
    previous = torch.full((3, 1), -0.6)
    desired = torch.tensor([[-0.4], [-0.4], [-0.8]])
    target, held = advance_gripper_actuator_targets(
        desired, previous, previous, torch.ones(3, dtype=torch.bool),
        torch.full((3, 2), 2.), contact_force_threshold=torch.tensor([[1.], [3.], [1.]]),
    )
    torch.testing.assert_close(target, previous + torch.tensor([[0.], [.02], [-.02]]))
    assert held.tolist() == [True, False, False]


def test_slow_handoff_scales_closure_but_keeps_contact_stop_and_opening_speed():
    previous = torch.full((5, 1), -.6)
    desired = torch.tensor([[-.4], [-.4], [-.4], [-.4], [-.8]])
    target, held = advance_gripper_actuator_targets(
        desired, previous, previous, torch.zeros(5, dtype=torch.bool),
        torch.tensor([[0., 0.], [2., 0.], [2., 2.], [0., 0.], [2., 2.]]),
        closing_speed_scale=torch.tensor([[.25], [.25], [.25], [1.], [.25]]),
        dt=.02)
    torch.testing.assert_close(target, previous + torch.tensor([[.005], [.0025], [0.], [.02], [-.02]]))
    assert held.tolist() == [False, False, True, False, False]
