"""Trajectory time laws never depend on another environment's path length."""

import pytest
import torch

from gr00t.rl.robot_control.precision import planning_tensor, command_tensor

from gr00t.rl.pick.planning import retime_grasp_approach_batch


@pytest.fixture(params=["cpu", "cuda"])
def paths(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    p = torch.tensor(
        [
            [[0.0, 0, 0.4], [0.1, 0, 0.4], [0.2, 0, 0.4]],
            [[10.0, 1, 0.4], [10.5, 1, 0.4], [11.0, 1, 0.4]],
        ],
        device=request.param,
    )
    q = p.new_tensor([1.0, 0, 0, 0]).expand(2, 3, 4)
    target = p.new_full((2, 3), 100)
    return p, q, target


def test_retiming_preserves_quintic_time_law_and_speed_limit(paths):
    p, q, target = paths
    path, valid = retime_grasp_approach_batch(p, q, target, 0.02, capacity=512)
    assert valid.all()
    for row in range(2):
        count = int(path[2][row])
        t = torch.linspace(0, 1, count, device=p.device, dtype=torch.float64)
        t = t.pow(3) * (10 + t * (-15 + 6 * t))
        expected = p[row, :1].double() + t[:, None] * (p[row, -1:].double() - p[row, :1].double())
        torch.testing.assert_close(path[0][row, :count], planning_tensor(expected))
    assert (path[0].diff(dim=1).norm(dim=-1) / 0.02).max() < 0.201


def test_retiming_capacity_failure_is_per_environment(paths):
    p, q, target = paths
    path, valid = retime_grasp_approach_batch(p, q, target, 0.02, capacity=128)
    assert valid.tolist() == [True, False]
    assert path[2][1] == 128
    assert path[2][0] < 128


@pytest.mark.parametrize("dt", [0, -1, float("nan"), float("inf")])
def test_retiming_rejects_invalid_time_before_device_work(dt):
    p = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError, match="positive"):
        retime_grasp_approach_batch(p, torch.zeros(1, 2, 4), p[:, -1], dt)
