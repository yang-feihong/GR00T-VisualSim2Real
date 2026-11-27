"""Constrain a VLNVerse door's hinge while its virtual bolt is engaged.

Like visual_wholebody's native door controller, switch the physical joint
limits instead of relying on a restoring torque to represent a locked bolt.
The asset's existing release/relock parameters and open limits are retained.
"""
import torch

from gr00t.rl.scene.door_physics import DoorPhysics


class HingeLatchLimits:
    def __init__(self, asset, hinge):
        self.view = asset.root_physx_view
        # PhysX joint-limit setters use CPU tensors, including in GPU scenes.
        self.limits = self.view.get_dof_limits().detach().cpu().clone()
        self.original = self.limits[:, hinge].clone()
        lower, upper = self.original.unbind(-1)
        positive = (lower.abs() <= 1.e-6) & (upper > 1.e-6)
        negative = (upper.abs() <= 1.e-6) & (lower < -1.e-6)
        if not torch.all(positive | negative):
            raise ValueError('VLNVerse hinge requires a zero closed endpoint and one open endpoint')
        self.hinge = hinge
        self.indices = torch.arange(len(self.limits), dtype=torch.int32)
        self.previous_locked = None

    def apply(self, locked):
        locked = locked.detach().cpu()
        if self.previous_locked is not None and torch.equal(locked, self.previous_locked):
            return
        # [0, 0] constrains either opening direction. Restore each door's own
        # original interval on release; leave all other joints untouched.
        self.limits[:, self.hinge] = torch.where(
            locked[:, None], torch.zeros_like(self.original), self.original)
        self.view.set_dof_limits(self.limits, self.indices)
        self.previous_locked = locked.clone()


class VlnverseDoorPhysics(DoorPhysics):
    """VLNVerse-only bolt constraints, using the existing articulation views."""

    def __init__(self, assets, asset_parameters=None):
        super().__init__(assets, asset_parameters)
        self._hinge_limits = None

    def step(self):
        super().step()
        if self._hinge_limits is None:
            self._hinge_limits = [HingeLatchLimits(asset, hinge)
                                  for asset, _, hinge, _, _ in self.groups]
        for limits, (_, latch, _, _, _) in zip(self._hinge_limits, self.groups, strict=True):
            limits.apply(latch.locked)
