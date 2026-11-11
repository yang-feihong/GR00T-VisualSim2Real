"""Small Cartesian command corrections around a stationary physical reference."""

import torch


class CartesianTargetTracking:
    def __init__(self, count, device):
        self.offset = torch.zeros(count, 3, device=device)

    def apply(self, rows, reference, actual, *, adapt, reset, retain, dt, axes=None, transverse_axis=None):
        offset = torch.where(reset[:, None], 0.0, self.offset[rows])
        error = reference - actual
        error = torch.where(error.abs() <= 0.0005, 0.0, error)
        if axes is not None:
            error = error * axes
        if transverse_axis is not None:
            axis = transverse_axis / transverse_axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            error = error - (error * axis).sum(-1, keepdim=True) * axis
            offset = offset - (offset * axis).sum(-1, keepdim=True) * axis
        delta = (1.5 * dt * error).clamp(-0.02 * dt, 0.02 * dt)
        advanced = offset + delta
        if transverse_axis is not None:
            advanced = advanced - (advanced * axis).sum(-1, keepdim=True) * axis
            bound = torch.where(axis.norm(dim=-1,keepdim=True)>0,.06,.04)
            scale = (bound / advanced.abs().amax(dim=-1,keepdim=True).clamp_min(1e-8)).clamp_max(1)
            projected = advanced * scale
            advanced = torch.where((axis.norm(dim=-1)>0)[:,None], projected, advanced.clamp(-.04,.04))
        else:
            advanced = advanced.clamp(-.04,.04)
        offset = torch.where(adapt[:, None], advanced, offset)
        offset = torch.where(retain[:, None], offset, 0.0)
        self.offset[rows] = offset
        return reference + offset
