"""Shared scene physics for handle-driven bolts without matching strike pockets.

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
    lock_stiffness_nm_per_rad: float=5000.
    lock_damping_nm_s_per_rad: float=100.
    unlocked_damping_nm_s_per_rad: float=.5


class NativeLatch:
    def __init__(self,cfg=None):
        self.cfg=cfg or NativeLatchCfg()
        self.locked=None

    def step(self,hinge_rad,hinge_velocity_rad_s,handle_rad):
        cfg=self.cfg
        if self.locked is None:self.locked=torch.ones_like(hinge_rad,dtype=torch.bool)
        # Retain measured signed positions/velocities; do not replace actual
        # angular velocity with a one-sided or zero-clipped value.
        retraction=handle_rad*(cfg.bolt_travel_m/cfg.handle_travel_rad)
        released=retraction>=cfg.release_retraction_m
        near_closed=hinge_rad.abs()<=cfg.relock_door_angle_rad
        relock=near_closed&(retraction<=cfg.relock_retraction_m)
        self.locked=torch.where(relock,torch.ones_like(self.locked),self.locked&~released)
        locked_effort=-cfg.lock_stiffness_nm_per_rad*hinge_rad-cfg.lock_damping_nm_s_per_rad*hinge_velocity_rad_s
        free_effort=-cfg.unlocked_damping_nm_s_per_rad*hinge_velocity_rad_s
        return dict(locked=self.locked.clone(),bolt_retraction_m=retraction,
                    hinge_effort_nm=torch.where(self.locked,locked_effort,free_effort))


class DoorPhysics:
    """Apply the original passive law to existing batched articulation handles."""

    def __init__(self, assets, asset_parameters=None):
        self.assets = tuple(assets)
        self.asset_parameters = asset_parameters
        self.groups = None

    def step(self):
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
                        cfg = NativeLatchCfg(**parameters[0])
                    else:
                        cfg = NativeLatchCfg(**{name: asset.data.joint_pos.new_tensor([row[name] for row in parameters])
                                                for name in parameters[0]})
                latch = NativeLatch(cfg)
                self.groups.append((asset, latch, hinge, handle, torch.zeros_like(asset.data.joint_pos)))
        for asset, latch, hinge, handle, effort in self.groups:
            state = latch.step(asset.data.joint_pos[:, hinge], asset.data.joint_vel[:, hinge],
                               asset.data.joint_pos[:, handle])
            effort.zero_()
            effort[:, hinge] = state['hinge_effort_nm']
            asset.set_joint_effort_target(effort)
