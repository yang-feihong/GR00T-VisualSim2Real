"""Small Cartesian command corrections around a stationary physical reference."""

import torch


class CartesianTargetTracking:
    def __init__(self, count, device):
        self.offset = torch.zeros(count, 3, device=device)

    def apply(self, rows, reference, actual, *, adapt, reset, retain, dt, axes=None):
        offset = torch.where(reset[:, None], 0.0, self.offset[rows])
        error = reference - actual
        error = torch.where(error.abs() <= 0.0005, 0.0, error)
        if axes is not None:
            error = error * axes
        delta = (1.5 * dt * error).clamp(-0.02 * dt, 0.02 * dt)
        offset = torch.where(adapt[:, None], (offset + delta).clamp(-0.04, 0.04), offset)
        offset = torch.where(retain[:, None], offset, 0.0)
        self.offset[rows] = offset
        return reference + offset
