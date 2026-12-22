"""Shared grasp geometry used by planning, endpoints and force feedback."""
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.motion_math import _quat_conjugate
from gr00t.rl.robot_control.precision import planning_precision

HANDLE_CONTACT_TOLERANCE_M = .0005
HANDLE_CONTACT_MIN_FORCE_N = 1.


def handle_contact_bearing(forces):
    """Handle-filtered load is unresolved contact, even without a valid clamp.

    Do not require a pair or an averaged contact point: a single jaw can still
    depress/hook the handle. This is a cleanup signal, not grasp acceptance.
    """
    return torch.isfinite(forces).all(-1) & (forces.norm(dim=-1) >= HANDLE_CONTACT_MIN_FORCE_N)


def measured_handle_clamp(points, forces):
    """Recognize opposed bearing from handle-filtered normal contact forces.

    PhysX's contact force matrix sums normal forces on each robot finger;
    friction is reported separately. Its contact positions are averaged, so
    they establish the pair's separation, not a triangle to query for normals.
    Accept oblique/edge grasps without requiring the nominal inward pad faces.
    """
    norms = forces.norm(dim=-1)
    present = torch.isfinite(points).all(-1) & handle_contact_bearing(forces)
    separation = points[..., 1, :] - points[..., 0, :]
    clamped = (present.all(-1)
               & ((forces[..., 0, :] * separation).sum(-1) < 0)
               & ((forces[..., 1, :] * separation).sum(-1) > 0)
               & ((forces[..., 0, :] * forces[..., 1, :]).sum(-1) < 0))
    return clamped, present.all(-1), torch.where(present, norms, 0.)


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
    proxy.refinement_model=model
    proxy.original_mesh_spec,_=outer_parts(model.fixed_parts+model.moving_parts)
    proxy.original_mesh_spec.contact_part_bodies = model.original_mesh_spec.contact_part_bodies
    proxy.original_mesh_spec.contact_model = proxy
    return proxy


def grasp_contact_tolerance(model,lever,rows,p,q,a,lengths):
    """Use an admitted goal's penetration as a fading arrival boundary."""
    from gr00t.rl.robot_control.path_acceptance import terminal_weight
    own=torch.arange(len(rows),device=rows.device);end=(lengths-1).clamp_max(p.shape[1]-1)
    fg,mg,*_=lever.gaps(rows,model,p[own,end],q[own,end],a[own,end],maximum_distance=.010)
    inherited=(-torch.stack((fg,mg),-1)).clamp_min(0)
    weight=terminal_weight(p,q,lengths,.05)
    return torch.maximum(p.new_full((*a.shape,2),HANDLE_CONTACT_TOLERANCE_M),
                         inherited[:,None]*weight[...,None])
