"""Default external path scoring uses the same predicates and costs in GPU batches."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU path scoring")


def geometry_and_collision():
    geometry = SimpleNamespace(select=lambda rows: SimpleNamespace(owners=rows))
    collision = SimpleNamespace(
        arm_joint_ids=torch.arange(6, device="cuda"),
        clearance=lambda g, roots, joints, **kw: roots.new_ones(roots.shape[:-1]),
        gripper_clearance=lambda g, p, q, **kw: p.new_ones(p.shape[:-1]),
    )
    return geometry, collision
