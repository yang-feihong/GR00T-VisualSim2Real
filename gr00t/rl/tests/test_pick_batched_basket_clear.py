"""Open-jaw release selection remains equivalent under batch planning."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU basket release")


class Geometry:
    def __init__(self, owners):
        self.owners = owners
        self.nonrobot_geometry = self

    def select(self, rows):
        return type(self)(self.owners[rows])

    def rigid_surface_clearance(self, p, q, points, **kwargs):
        return p.new_full(p.shape[:-1], 0.02)
