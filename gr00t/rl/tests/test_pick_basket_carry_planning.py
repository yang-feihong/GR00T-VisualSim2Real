"""Basket lift selection and all retimed surface samples survive GPU batching."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU basket lift planner")


class Geometry:
    def __init__(self, owners):
        self.owners = owners
        self.nonrobot_geometry = self

    def select(self, rows):
        return type(self)(self.owners[rows])

    def rigid_surface_clearance(self, positions, quats, points, **kwargs):
        return positions.new_ones(positions.shape[:-1])
