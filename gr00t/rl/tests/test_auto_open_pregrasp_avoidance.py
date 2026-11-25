from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.robot_control.motion_targets import PaddedPathBank
from gr00t.rl.auto_open.tensor_stage_planning import GPUStagePlanningMixin


@pytest.mark.parametrize("bad", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_precomputed_route_uses_one_parallel_inverse_and_rejects_inaccurate_samples(bad, dtype):
    planner = GPUStagePlanningMixin()
    planner.path_diagnostics = []
    planner._record_stats = lambda *args, **kwargs: None
    bank = PaddedPathBank(2, 8, "cpu")
    failures, calls = [], []
    fsm = SimpleNamespace(
        device="cpu", env=None,
        grasp_path=bank,
        fail=lambda rows, code: failures.append((rows.tolist(), code)),
    )
    positions = torch.zeros(2, 8, 3, dtype=dtype)
    orientations = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=dtype).expand(2, 8, -1).clone()
    lengths = torch.tensor([4, 6])

    def inverse(fsm, state, rows, p, q, sizes):
        owner, sample = torch.where(torch.arange(8)[None] < sizes[:, None])
        calls.append(len(sample))
        error = torch.zeros(len(sample), 3)
        if bad:
            error[(owner == 0) & (sample > 0), 0] = 0.01
        return (
            SimpleNamespace(
                command_position_world=p[owner, sample],
                command_orientation_world_wxyz=q[owner, sample],
                position_error=error,
                orientation_error=torch.zeros_like(error),
            ),
            owner,
            sample,
        )

    planner._inverse_pose_bank = inverse
    planned, valid = planner._stage_path(
        fsm,
        dict(ee_pos=positions[:,0]+.1, ee_orn=orientations[:,0],
             ee_goal_cart_world=positions[:,0], ee_goal_orn_quat_world=orientations[:,0]),
        torch.arange(2),
        "grasp_path",
        "grasp_path",
        positions[:, -1],
        orientations[:, -1],
        samples=(positions, orientations, lengths),
        inverse_tolerance_m=1.0e-4,
    )
    assert calls == [10, 10]  # Target inverse, then actual float32 publication inverse.
    assert valid.tolist() == [not bad, True]
    assert planned.tolist() == ([1] if bad else [0, 1])
    assert bank.positions.dtype == torch.float32
    torch.testing.assert_close(bank.positions[planned], positions[planned].float())
    torch.testing.assert_close(bank.orientations[planned], orientations[planned].float())
    assert [rows for rows, _ in failures if rows] == ([[0]] if bad else [])
