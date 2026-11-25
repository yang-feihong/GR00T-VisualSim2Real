"""A transient contact feature must not poison a recovered height fit."""
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.auto_open.joint_grasp_lever import LeverSurfaces


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_height_fit_recovers_without_extra_queries_and_keeps_final_gates(dtype):
    # Rows: recovered, always good, late failure, always bad, empty, blocked
    # opening. Normals change as the nearest jaw feature changes during fitting.
    directions = torch.tensor([
        [-.03, -.13, .997, .997],
        [1., 1., 1., 1.],
        [1., 1., 1., .1],
        [.1, .1, .1, .1],
        [1., 1., 1., 1.],
        [1., 1., 1., 1.],
    ], dtype=dtype)
    fixed_calls, moving_calls = [], []

    def fixed_query(points, maximum_distance):
        fixed_calls.append(points.clone())
        z = directions[:, len(fixed_calls)-1]
        normals = torch.zeros_like(points)
        normals[..., 0] = torch.sqrt(1-z.square())[:, None]
        normals[..., 2] = z[:, None]
        return points.new_full(points.shape[:-1], .001), normals

    def moving_query(points, maximum_distance):
        moving_calls.append(points.clone())
        gap = points.new_full(points.shape[:-1], .002)
        gap[-1] = .0005  # Opening lacks the required 1 mm clearance.
        return gap, torch.zeros_like(points)

    lever = LeverSurfaces.__new__(LeverSurfaces)
    lever.pose = torch.zeros((6, 7), dtype=dtype)
    lever.pose[:, 3] = 1
    lever.points = torch.zeros((6, 2, 3), dtype=dtype)
    lever.mask = torch.ones((6, 2), dtype=torch.bool)
    lever.mask[4] = False
    model = SimpleNamespace(
        fixed=SimpleNamespace(query=fixed_query),
        moving=SimpleNamespace(query=moving_query),
        pivot=torch.zeros(3, dtype=dtype),
        moving_pose=lambda angles: angles.new_tensor([1., 0., 0., 0.]).expand(6, -1),
    )
    positions = torch.zeros((6, 3), dtype=dtype)
    orientations = lever.pose[:, 3:7].clone()
    p, angle, valid = lever.align_height_and_close(
        torch.arange(6), model, positions, orientations,
        torch.full((6,), -1., dtype=dtype), torch.zeros(6, dtype=dtype))

    assert valid.tolist() == [True, True, False, False, False, False]
    assert len(fixed_calls) == 4
    assert len(moving_calls) == 12  # Open + closed + ten bisection steps.
    assert torch.isfinite(p[[0, 1, 2, 3, 5]]).all()
    assert torch.equal(positions, torch.zeros_like(positions))
    assert torch.equal(angle, torch.zeros_like(angle))
