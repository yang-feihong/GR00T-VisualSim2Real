"""Bolt state and passive damping for native scene doors.

Only the dynamic relationship changes: no source frame is cut and no new bolt
geometry is inserted into it. The 30mm travel/20mm release follows Doorman's
handle-to-latch relationship. Positive handle position means pressing down.
"""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class NativeLatchCfg:
    handle_travel_rad: float=math.radians(45.)
    bolt_travel_m: float=.03
    release_retraction_m: float=.02
    relock_retraction_m: float=.001
    relock_door_angle_rad: float=math.radians(.5)
    unlocked_damping_nm_s_per_rad: float=.5

    @classmethod
    def from_parameters(cls, parameters):
        """Read archived assets without reviving their retired spring lock."""
        return cls(**{name: value for name, value in parameters.items()
                      if name not in ('lock_stiffness_nm_per_rad', 'lock_damping_nm_s_per_rad')})


class NativeLatch:
    def __init__(self,cfg=None):
        self.cfg=cfg or NativeLatchCfg()
        self.locked=None

    def step(self,hinge_rad,hinge_velocity_rad_s,handle_rad, *, allow_relock=None):
        cfg=self.cfg
        if self.locked is None:
            self.locked=hinge_rad.abs()<=cfg.relock_door_angle_rad
        # Retain measured signed positions/velocities; do not replace actual
        # angular velocity with a one-sided or zero-clipped value.
        retraction=handle_rad*(cfg.bolt_travel_m/cfg.handle_travel_rad)
        released=retraction>=cfg.release_retraction_m
        near_closed=hinge_rad.abs()<=cfg.relock_door_angle_rad
        relock=near_closed&(retraction<=cfg.relock_retraction_m)
        if allow_relock is not None:
            relock &= allow_relock
        self.locked=torch.where(relock,torch.ones_like(self.locked),self.locked&~released)
        free_effort=-cfg.unlocked_damping_nm_s_per_rad*hinge_velocity_rad_s
        return dict(locked=self.locked.clone(),bolt_retraction_m=retraction,
                    hinge_effort_nm=torch.where(self.locked,torch.zeros_like(free_effort),free_effort))


class DoorPhysics:
    """Evaluate bolt state and passive damping on existing articulation views.

    Door constraints are applied by the scene-specific physics driver.
    """

    def __init__(self, assets, asset_parameters=None):
        self.assets = tuple(assets)
        self.asset_parameters = asset_parameters
        self.groups = None

    def locked_state(self, group_env_ids, num_envs):
        """Snapshot the lock state actually applied, in environment row order.

        Observing never advances the latch or reconstructs it from joint angles.
        Before the first physics update there is no applied state to report.
        """
        if not self.groups or any(latch.locked is None for _, latch, *_ in self.groups):
            return None
        output = torch.empty(num_envs, dtype=torch.bool,
                             device=self.groups[0][1].locked.device)
        for (_, latch, *_), rows in zip(self.groups, group_env_ids, strict=True):
            output[rows] = latch.locked
        return output

    def _initialize_groups(self):
        if self.groups is None:
            self.groups = []
            for asset in self.assets:
                hinge = asset.joint_names.index('hinge_joint')
                handle = asset.joint_names.index('handle_joint')
                cfg = NativeLatchCfg(unlocked_damping_nm_s_per_rad=0.)
                if self.asset_parameters is not None:
                    parameters = [self.asset_parameters[str(path) if str(path) in self.asset_parameters
                                                       else str(path).rsplit('/', 1)[0]]
                                  for path in asset.root_physx_view.prim_paths]
                    if all(row == parameters[0] for row in parameters):
                        cfg = NativeLatchCfg.from_parameters(parameters[0])
                    else:
                        cfg = NativeLatchCfg.from_parameters({name: asset.data.joint_pos.new_tensor([row[name] for row in parameters])
                                                for name in parameters[0]})
                latch = NativeLatch(cfg)
                self.groups.append((asset, latch, hinge, handle, torch.zeros_like(asset.data.joint_pos)))

    def _step_latch(self, asset, latch, hinge, handle):
        return latch.step(asset.data.joint_pos[:, hinge], asset.data.joint_vel[:, hinge],
                          asset.data.joint_pos[:, handle])

    def step(self):
        self._initialize_groups()
        for asset, latch, hinge, handle, effort in self.groups:
            state = self._step_latch(asset, latch, hinge, handle)
            effort.zero_()
            effort[:, hinge] = state['hinge_effort_nm']
            asset.set_joint_effort_target(effort)
