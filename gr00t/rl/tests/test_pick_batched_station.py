"""Initial station ranking and endpoint admission preserve independent scene decisions."""

from dataclasses import dataclass

import pytest
import torch


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU initial station screening")
    return request.param


@dataclass
class Result:
    arm_joint_positions: torch.Tensor
    position_error: torch.Tensor
    exact: torch.Tensor


class Geometry:
    def __init__(self, scenes):
        self.scenes, self.device = scenes, scenes.device

    def select(self, rows):
        return Geometry(self.scenes[rows])

    def visible(self, origins, ends):
        assert origins.shape[0] == len(self.scenes)
        return torch.ones(origins.shape[:-1], dtype=torch.bool, device=origins.device)


class Collision:
    def __init__(self, device):
        self.arm_joint_ids = torch.arange(6, device=device)

    def clearance(self, geometry, roots, joints, **kwargs):
        assert kwargs["include_gripper"] is False
        # Both the packed and scalar calls must retain their scene's BVH.
        scene = geometry.scenes.expand(len(roots))
        assert ((roots[:, 0] - scene).abs() < 1).all()
        return roots.new_full(roots.shape[:-1], 0.03)

    def gripper_clearance(self, geometry, points, orientations, **kwargs):
        if "maximum_distance_m" in kwargs:
            assert kwargs["maximum_distance_m"] == 0.0021
        assert points.shape[0] == len(geometry.scenes)
        assert ((points[..., 0] - geometry.scenes[:, None]).abs() < 2).all()
        return points.new_full(points.shape[:-1], 0.03)
