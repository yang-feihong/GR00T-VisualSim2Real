"""Finite spring work needed to press a virtual bolt past its strike."""
import math

import torch


CLOSING_REFERENCE_SPEED_RAD_S = math.radians(20.)
STRIKE_COMPRESSION_RAD = math.radians(1.)


class ClosingLatchResistance:
    """A short spring stroke, followed by the bolt slipping past the strike.

    The reference speed sets spring work from each door's actual inertia.
    Velocity never decides passage: external torque can compress the spring
    arbitrarily slowly, while a freely moving door must supply enough energy.
    """

    def __init__(self, angles, opening_sign, hinge_inertia):
        if not bool((torch.isfinite(angles) & (angles > 0)).all()):
            raise ValueError('Closing latch requires finite positive zero-gap angles')
        inertia = torch.as_tensor(hinge_inertia, device=angles.device, dtype=angles.dtype)
        if inertia.shape != angles.shape or not bool((torch.isfinite(inertia) & (inertia > 0)).all()):
            raise ValueError('Closing latch requires a positive hinge inertia per door')
        self.angles = angles
        self.opening_sign = opening_sign.to(angles)
        self.stroke = torch.minimum(torch.full_like(angles, STRIKE_COMPRESSION_RAD), angles*.5)
        self.exit_angles = angles-self.stroke
        self.energy = .5*inertia*CLOSING_REFERENCE_SPEED_RAD_S**2
        self.stiffness = 2*self.energy/self.stroke.square()
        self.passed = torch.zeros_like(angles, dtype=torch.bool)
        self.effort = torch.zeros_like(angles)

    def reset(self, rows):
        self.passed[rows] = False
        self.effort[rows] = 0.

    def step(self, position, retracted):
        angle = position*self.opening_sign
        # Returning to the open side rearms the same physical spring stroke.
        self.passed &= angle < self.angles
        # Existing closed/reset doors have already passed the strike.
        self.passed |= angle <= self.exit_angles
        compression = (self.angles-angle).clamp(min=0.)
        compression = torch.minimum(compression, self.stroke)
        active = ~self.passed & ~retracted
        self.effort = torch.where(active, self.opening_sign*self.stiffness*compression, 0.)
        return self.passed | retracted
