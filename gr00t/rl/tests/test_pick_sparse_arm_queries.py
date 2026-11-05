"""Sparse collision requests preserve owner frames and omit inactive FK work."""

import pytest
import torch

from gr00t.rl.pick.collision import ArmCollisionSamples


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sparse_arm_queries_keep_dense_distances_and_batch_owners(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("GPU collision requests")
    arm = ArmCollisionSamples.__new__(ArmCollisionSamples)
    arm.parts = [(0, torch.zeros(2, 3, device=device)), (2, torch.ones(3, 3, device=device))]
    root = torch.zeros(3, 2, 4, 13, device=device)
    root[..., 3] = 1
    root[..., 0] = torch.arange(3, device=device)[:, None, None]
    joints = torch.full((3, 2, 4, 6), 0.1, device=device)
    counts = []

    class Geometry:
        def __init__(self, labels):
            self.labels = labels

        def select(self, rows):
            return Geometry(self.labels[rows])

        def rigid_surface_clearance(self, positions, orientations, points, **kwargs):
            counts.append(positions.numel() // 3)
            labels = self.labels.reshape(-1, *([1] * (positions.ndim - 2)))
            return positions[..., 0] * 0.001 + labels * 0.01 + 0.1

    geometry = Geometry(torch.arange(3, device=device).float())
    dense = arm.clearance(geometry, root, joints)
    mask = torch.arange(24, device=device).reshape(3, 2, 4).remainder(3) == 0
    counts.clear()

    def forbidden(*args, **kwargs):
        raise AssertionError("Sparse collision requests must not transfer tensors to the host")

    with monkeypatch.context() as scope:
        for name in ("cpu", "item", "tolist"):
            scope.setattr(torch.Tensor, name, forbidden)
        sparse = arm.clearance(geometry, root, joints, query_mask=mask)
    torch.testing.assert_close(sparse[mask], dense[mask], rtol=0, atol=0)
    assert sparse[~mask].eq(2).all()
    assert counts == [8, 8]
    counts.clear()
    empty = arm.clearance(geometry, root, joints, query_mask=torch.zeros_like(mask))
    assert not counts and empty.eq(2).all()
