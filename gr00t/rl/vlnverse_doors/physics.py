"""Constrain a VLNVerse door's hinge while its virtual bolt is engaged.

Like visual_wholebody's native door controller, switch the physical joint
limits instead of relying on a restoring torque to represent a locked bolt.
The asset's existing release/relock parameters and open limits are retained.
"""
import torch

from gr00t.rl.scene.door_physics import DoorPhysics
from gr00t.rl.scene.closing_latch import ClosingLatchResistance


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
        self.opening_sign = torch.where(positive, 1., -1.)
        self.indices = torch.arange(len(self.limits), dtype=torch.int32)
        self.previous_limits = None

    def apply(self, locked):
        locked = locked.detach().cpu()
        # [0, 0] constrains either opening direction. Restore each door's own
        # original interval on release; leave all other joints untouched.
        self.limits[:, self.hinge] = torch.where(
            locked[:, None], torch.zeros_like(self.original), self.original)
        if self.previous_limits is not None and torch.equal(self.limits, self.previous_limits):
            return
        self.view.set_dof_limits(self.limits, self.indices)
        self.previous_limits = self.limits.clone()


class VlnverseDoorPhysics(DoorPhysics):
    """VLNVerse-only bolt constraints, using the existing articulation views."""

    def __init__(self, assets, asset_parameters=None, *, closing_angles=None):
        super().__init__(assets, asset_parameters)
        self._hinge_limits = None
        self._closing_resistance = None
        self._closing_angles = closing_angles

    def step(self):
        self._initialize_groups()
        if self._hinge_limits is None:
            self._hinge_limits = [HingeLatchLimits(asset, hinge)
                                  for asset, _, hinge, _, _ in self.groups]
            self._closing_resistance = []
            for index, ((asset, _, hinge, _, _), limits) in enumerate(zip(self.groups, self._hinge_limits, strict=True)):
                if self._closing_angles is None:
                    from gr00t.rl.scene.latch_clearance import asset_closing_angles
                    angles = asset_closing_angles(asset, limits.opening_sign,
                                                  limits.original.abs().amax(-1))
                else:
                    angles = torch.as_tensor(self._closing_angles[index], device=asset.data.joint_pos.device,
                                             dtype=asset.data.joint_pos.dtype)
                mass = asset.root_physx_view.get_generalized_mass_matrices()
                # Generalized matrices include six root coordinates only for
                # floating bases. Scene doors normally have a fixed frame.
                offset = mass.shape[-1]-asset.data.joint_pos.shape[-1]
                if offset not in (0, 6):
                    raise ValueError('Unexpected scene-door generalized mass layout')
                inertia = mass[:, offset+hinge, offset+hinge].clone()
                self._closing_resistance.append(ClosingLatchResistance(angles, limits.opening_sign, inertia))
        super().step()
        for limits, (_, latch, _, _, _) in zip(self._hinge_limits, self.groups, strict=True):
            limits.apply(latch.locked)

    def _step_latch(self, asset, latch, hinge, handle):
        index = next(i for i, group in enumerate(self.groups) if group[0] is asset)
        resistance = self._closing_resistance[index]
        handle_rad = asset.data.joint_pos[:, handle]
        retracted = handle_rad*(latch.cfg.bolt_travel_m/latch.cfg.handle_travel_rad) >= latch.cfg.release_retraction_m
        allowed = resistance.step(asset.data.joint_pos[:, hinge], retracted)
        state = latch.step(asset.data.joint_pos[:, hinge], asset.data.joint_vel[:, hinge], handle_rad,
                           allow_relock=allowed)
        state['hinge_effort_nm'] += torch.where(latch.locked, 0., resistance.effort)
        return state

    def reset(self, group_env_ids, env_ids):
        """Explicit episode resets clear admission without changing geometry."""
        if self._closing_resistance is None:
            return
        for owners, resistance, (asset, latch, hinge, _, _) in zip(group_env_ids, self._closing_resistance, self.groups, strict=True):
            rows = torch.arange(len(owners), device=owners.device) if env_ids is None else torch.where(
                torch.isin(owners, env_ids.to(owners.device)))[0]
            resistance.reset(rows)
            if latch.locked is not None:
                near_closed = asset.data.joint_pos[:, hinge].abs() <= latch.cfg.relock_door_angle_rad
                latch.locked[rows] = near_closed[rows]
