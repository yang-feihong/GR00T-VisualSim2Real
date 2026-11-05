"""Cartesian correction reaches the physical goal without weakening acceptance."""

import pytest
import torch

from gr00t.rl.pick.target_tracking import CartesianTargetTracking


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_stationary_bias_converges_and_release_preserves_reference(device):
    feedback = CartesianTargetTracking(2, device)
    goal = torch.tensor([[0.2, -0.1, 0.85], [0.1, 0.2, 0.75]], device=device)
    plant_bias = goal.new_tensor([[0.006, -0.008, -0.005], [-0.004, 0.005, -0.006]])
    rows = torch.arange(2, device=device)
    actual = goal + plant_bias
    active = torch.ones(2, device=device, dtype=torch.bool)
    for i in range(220):
        previous = feedback.offset.clone()
        command = feedback.apply(
            rows, goal, actual, adapt=active, reset=active & (i == 0), retain=active, dt=0.02
        )
        assert (feedback.offset - previous).abs().max() <= 0.000401
        actual = command + plant_bias
    assert (actual - goal).abs().max() < 0.00051
    held = feedback.apply(rows, goal, actual, adapt=~active, reset=~active, retain=active, dt=0.02)
    torch.testing.assert_close(held, command)
    released = feedback.apply(
        rows, goal, actual, adapt=~active, reset=~active, retain=~active, dt=0.02
    )
    torch.testing.assert_close(released, goal)
    assert not feedback.offset.any()


def test_horizontal_correction_does_not_add_second_low_height_integrator():
    feedback = CartesianTargetTracking(1, "cpu")
    rows = torch.tensor([0])
    goal = torch.tensor([[0.2, 0.1, 0.1]])
    active = torch.tensor([True])
    feedback.apply(
        rows,
        goal,
        goal + 0.01,
        adapt=active,
        reset=active,
        retain=active,
        dt=0.02,
        axes=torch.tensor([[1.0, 1.0, 0.0]]),
    )
    assert (feedback.offset[0, :2] < 0).all()
    assert feedback.offset[0, 2] == 0
