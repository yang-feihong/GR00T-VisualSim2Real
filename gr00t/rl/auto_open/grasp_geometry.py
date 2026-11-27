"""Shared grasp geometry used by planning, endpoints and force feedback."""
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.motion_math import _quat_conjugate
from gr00t.rl.robot_control.precision import planning_precision

HANDLE_CONTACT_TOLERANCE_M = .0005


def contact_pair_geometry(points, fixed_normal, moving_normal):
    """Check a real contact pair in the TCP frame, without a fitted lever center.

    Jaw surface normals point into the space between the fingers. The two
    points may lie at different axial locations on an irregular handle.
    """
    separation = points[..., 1, :] - points[..., 0, :]
    opposed = (
        torch.isfinite(points).all(dim=(-1, -2))
        & ((separation * fixed_normal).sum(-1) > 0)
        & ((separation * moving_normal).sum(-1) < 0)
    )
    clamping = (
        (fixed_normal[..., 0].abs() < .65)
        & (moving_normal[..., 0].abs() < .65)
        & ((fixed_normal * moving_normal).sum(-1) < -.7)
    )
    return opposed, clamping



@planning_precision
def world_boxes(model,positions,orientations,angles):
    local=model.boxes(angles)
    return positions[...,None,None,:]+rotate(orientations[...,None,None,:],local)



def lever_end_reserves(model,center,position,orientation,free_axis,half,radius):
    """Measure handle-root/free-end reserve at an EE endpoint."""
    inverse=_quat_conjugate(orientation)
    local_center=rotate(inverse,center-position)
    local_free=rotate(inverse,free_axis)
    sign=torch.where(local_free[...,1]>=0,1.,-1.)
    jaw_y=torch.cat((model.fixed_triangles[...,1].reshape(-1),
                     model.moving_triangles[...,1].reshape(-1)+model.pivot[1]))
    a=(jaw_y.amin()-local_center[...,1])*sign
    b=(jaw_y.amax()-local_center[...,1])*sign
    return half+radius+torch.minimum(a,b),half+radius-torch.maximum(a,b)



def original_hand_scene(model,scene):
    from gr00t.rl.robot_control.convex_mesh_collision import OriginalMeshScene
    return OriginalMeshScene(scene,model.original_mesh_spec)




def reduced_grasp_model(model):
    """Retain exact contact surfaces; reduce only noncontact convex queries."""
    from copy import copy
    from gr00t.rl.robot_control.convex_proxy import outer_parts
    proxy=copy(model)
    proxy.original_mesh_spec,_=outer_parts(model.fixed_parts+model.moving_parts)
    return proxy
