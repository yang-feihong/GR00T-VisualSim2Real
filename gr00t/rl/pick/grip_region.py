"""Construct transverse grip intervals from the two inner contact surfaces."""
from functools import lru_cache
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


@lru_cache(maxsize=8)
def contact_vertices(device, dtype):
    from gr00t.rl.pick.pocket import _contact_colliders
    clouds = []
    for name, triangles in _contact_colliders().items():
        p = torch.as_tensor(triangles, device=device, dtype=dtype).reshape(-1, 3)
        if name == 'fixed_contact_surfaces':
            p = (p-p.new_tensor([.1, 0, 0])) @ p.new_tensor([[1,0,0],[0,0,1],[0,-1,0]])
        clouds.append(p.unique(dim=0))
    return tuple(clouds)


def grip_width_interval(points, mask, object_state, positions, orientations, width):
    """Keep the object center inside both effective contact footprints.

    Bounds describe EE translations along width, perpendicular to insertion and
    closing. A small object may straddle the edge of the jaw footprint. Large objects
    receive a stronger centering preference while their center stays supported.
    The center is a geometric proxy, not a measured center of mass.
    """
    world = _quat_rotate(object_state[:, None, 3:7], points)
    relative = object_state[:, None, :3]-positions
    projection = torch.einsum('npi,nji->njp', world, width) + (relative*width).sum(-1)[...,None]
    low = projection.masked_fill(~mask[:,None], torch.inf).amin(-1)
    high = projection.masked_fill(~mask[:,None], -torch.inf).amax(-1)
    center = (low+high)/2
    inverse = orientations.clone(); inverse[...,1:] *= -1
    local_width = _quat_rotate(inverse, width)
    lower, upper = torch.full_like(low, -torch.inf), torch.full_like(high, torch.inf)
    contact_span = torch.full_like(high, torch.inf)
    for cloud in contact_vertices(str(points.device), points.dtype):
        contact = torch.einsum('nji,vi->njv', local_width, cloud)
        a, b = contact.amin(-1), contact.amax(-1)
        contact_span = torch.minimum(contact_span, b-a)
        lower = torch.maximum(lower, center-b)
        upper = torch.minimum(upper, center-a)
    centering_weight = ((high-low)/contact_span.clamp_min(1e-6)).clamp_min(1)
    return lower, upper, centering_weight


def intersect_height(lower, upper, positions, width, required_height, enabled):
    """Intersect the grip interval with a half-space before selecting positions."""
    dz = width[...,2]
    need = required_height-positions[...,2]
    safe = torch.where(dz.abs() > 1e-7, dz, torch.ones_like(dz))
    boundary = need/safe
    lower = torch.where(enabled & (dz>1e-7), torch.maximum(lower, boundary), lower)
    upper = torch.where(enabled & (dz<-1e-7), torch.minimum(upper, boundary), upper)
    impossible = enabled & (dz.abs()<=1e-7) & (need>1e-6)
    lower = torch.where(impossible, torch.full_like(lower, torch.inf), lower)
    return lower, upper
