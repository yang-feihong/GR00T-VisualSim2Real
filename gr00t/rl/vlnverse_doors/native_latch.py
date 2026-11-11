"""Handle-driven virtual bolt for CAD without a matching strike-pocket mesh.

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
