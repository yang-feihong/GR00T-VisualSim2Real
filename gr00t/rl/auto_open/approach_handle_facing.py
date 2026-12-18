"""Soft body-heading preference toward the handle, independent of arm aiming."""
import torch

HANDLE_FACING_WEIGHT = .1


def handle_facing_cost(poses, handle):
    """1-cos(yaw-bearing), with a zero cost at a degenerate XY target.

    poses: [...,3], handle: broadcastable [...,2 or 3]. This complements
    the door-normal heading cost; neither term rejects a feasible stance.
    """
    direction=handle[...,:2].to(poses)-poses[...,:2]
    distance=direction.norm(dim=-1)
    forward=torch.stack((poses[...,2].cos(),poses[...,2].sin()),-1)
    cosine=(forward*direction).sum(-1)/distance.clamp_min(1e-8)
    return torch.where(distance>1e-8,1-cosine.clamp(-1,1),torch.zeros_like(distance))
