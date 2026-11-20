"""Construct transverse grip intervals from the two inner contact surfaces."""
from functools import lru_cache
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


@lru_cache(maxsize=8)
def contact_vertices(device, dtype):
    # The pocket ray maps intentionally read the full mechanism to discover
    # curved surfaces. Their bounding vertex cloud is NOT a finger footprint.
    # Use the authored finger pieces and the same60-degree transforms as A/F.
    import numpy as np
    from pxr import Usd
    from gr00t.rl.utils.b2z1_asset import ROBOT_USD
    from gr00t.rl.robot_control.geometry import ROBOT_COLLIDER_SPECS, _read_collider_points
    from gr00t.rl.robot_control.kinematics import _arm_offset_tensors
    from gr00t.rl.pick.collision import moving_jaw_in_wrist
    stage=Usd.Stage.Open(str(ROBOT_USD))
    offsets=_arm_offset_tensors(torch.float64,'cpu')
    shift=offsets[7]+offsets[8]
    tool=torch.tensor([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],dtype=torch.float64)
    clouds=[]
    for label in ('fixed_finger','moving_finger'):
        body_name,_,tokens=next(v for v in ROBOT_COLLIDER_SPECS if v[1]==label)
        body=next(p for p in stage.Traverse() if p.GetName()==body_name)
        geom=_read_collider_points(stage,body,tokens)
        raw=torch.from_numpy(np.unique(geom.triangles_body.reshape(-1,3),axis=0)).double()
        if label=='moving_finger':
            raw=moving_jaw_in_wrist(raw,aperture_rad=torch.pi/3)
        clouds.append(((raw-shift)@tool).to(device=device,dtype=dtype))
    return tuple(clouds)


def grip_width_interval(points, mask, object_state, positions, orientations, width):
    """Keep the object center inside both effective contact footprints.

    Bounds describe EE translations along width, perpendicular to insertion and
    closing. A small object may straddle the edge of the jaw footprint. The permitted interval keeps the center supported.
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
    for cloud in contact_vertices(str(points.device), points.dtype):
        contact = torch.einsum('nji,vi->njv', local_width, cloud)
        a, b = contact.amin(-1), contact.amax(-1)
        lower = torch.maximum(lower, center-b)
        upper = torch.minimum(upper, center-a)
    return lower, upper
