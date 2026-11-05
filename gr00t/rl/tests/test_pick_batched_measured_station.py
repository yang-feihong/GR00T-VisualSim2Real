"""Measured candidates preserve scalar gates, floor reference, ordering and scene ownership."""

import pytest
import torch


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU measured station screening")
    return request.param


class Geometry:
    def __init__(self, rows):
        self.rows = rows

    def select(self, rows):
        return Geometry(self.rows[rows])

    def visible(self, origins, ends):
        assert len(origins) == len(self.rows)
        shape = origins.shape[:-1]
        return (self.rows != 2).reshape(len(self.rows), *([1] * (len(shape) - 1))).expand(shape)


class Collision:
    def gripper_clearance(self, geometry, poses, quats, *, maximum_distance_m=None):
        assert len(geometry.rows) == len(poses)
        return poses.new_full(poses.shape[:-1], min(0.01, maximum_distance_m or 0.01))

    def gripper_closing_clearance(
        self, geometry, poses, quats, aperture, *, maximum_distance_m=None
    ):
        # The second scene rejects yaw zero; others cannot borrow its clearance.
        blocked = (geometry.rows[:, None] == 1) & (quats[..., 3].abs() < 0.05)
        return torch.where(blocked, 0.0, min(0.01, maximum_distance_m or 0.01))
