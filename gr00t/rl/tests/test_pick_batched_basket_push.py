"""Pooled closed-jaw plans preserve direction choice, geometry checks and time law."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU basket pushing")


class Geometry:
    def __init__(self, owners):
        self.owners = owners
        self.nonrobot_geometry = self

    def select(self, rows):
        return type(self)(self.owners[rows])

    def rays(self, origins, targets):
        delta = targets - origins
        return (
            origins + 0.475 * delta,
            -delta / delta.norm(dim=-1, keepdim=True),
            delta.norm(dim=-1) * 0.475,
        )
