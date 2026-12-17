"""Finite authored jaw-pocket geometry and closed-grasp acceptance."""
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.motion_math import _quat_conjugate
from gr00t.rl.robot_control.precision import planning_precision


@planning_precision
def closed_handle_capture(model,lever,rows,p,q,angle,closed,*,closed_tolerance_rad=.01):
    """Closed grasp acceptance, distinct from whether the pocket is occupied."""
    result=torch.zeros(len(rows),device=rows.device,dtype=torch.bool)
    active=torch.where((angle-closed).abs()<=closed_tolerance_rad)[0]
    if len(active):
        result[active]=handle_pocket_occupied(model,lever,rows[active],
            p[active],q[active],angle[active])
    return result


@planning_precision
def handle_pocket_occupied(model,lever,rows,p,q,angle):
    """Require an entire CAD cross-section in the finite inner jaw pocket.

    Slice actual triangles at the middle of the common pad span. Testing edge
    intersections also detects thin sections whose vertices lie outside that
    plane; a nearby handle center or a closed empty gripper cannot pass.
    """
    result=torch.zeros(len(rows),device=rows.device,dtype=torch.bool)
    for begin in range(0,len(rows),128):
        oi=torch.arange(begin,min(begin+128,len(rows)),device=rows.device);rr=rows[oi]
        moving=rotate(model.moving_pose(angle[oi])[:,None],model.moving_triangles.reshape(-1,3))+model.pivot
        # Use inward pad faces, not the outer hull or wrist bounds.
        fn=torch.cross(model.fixed_triangles[:,1]-model.fixed_triangles[:,0],
            model.fixed_triangles[:,2]-model.fixed_triangles[:,0],dim=-1)
        fm=fn[:,2]/fn.norm(dim=-1).clamp_min(1e-12)>.9
        fixed_pad=model.fixed_triangles[fm].reshape(-1,3)
        normals=torch.cross(moving[:,1::3]-moving[:,0::3],moving[:,2::3]-moving[:,0::3],dim=-1)
        inward=normals[...,2]/normals.norm(dim=-1).clamp_min(1e-12)<-.9
        moving_tri=moving.reshape(len(oi),-1,3,3)
        low=torch.where(inward[:,:,None,None],moving_tri,torch.inf).amin((1,2))
        high=torch.where(inward[:,:,None,None],moving_tri,-torch.inf).amax((1,2))
        if not len(fixed_pad):return result
        xlo=torch.maximum(fixed_pad[:,0].amin(),low[:,0])
        xhi=torch.minimum(fixed_pad[:,0].amax(),high[:,0])
        ylo=torch.maximum(fixed_pad[:,1].amin(),low[:,1])
        yhi=torch.minimum(fixed_pad[:,1].amax(),high[:,1])
        zlo=model.fixed_inward_plane.expand_as(xlo)
        zhi=low[:,2]
        idx=lever.root_target_indices[rr]
        tri=lever.capture_triangles[idx];mask=lever.capture_triangle_mask[idx]
        pose=lever.pose[rr]
        world=pose[:,None,None,:3]+rotate(pose[:,None,None,3:7],tri)
        local=rotate(_quat_conjugate(q[oi])[:,None,None],world-p[oi,None,None])
        left,right=local,local.roll(-1,2)
        cut=(ylo+yhi)/2
        a,b=left[...,1]-cut[:,None,None],right[...,1]-cut[:,None,None]
        denominator=a-b
        coplanar=(a.abs()<1e-9)&(b.abs()<1e-9)
        hit=mask[:,:,None]&(((a*b<=0)&(denominator.abs()>1e-12))|coplanar)
        fraction=torch.where(denominator.abs()>1e-12,a/denominator,torch.zeros_like(a))
        point=left+fraction[...,None]*(right-left)
        inside=(point[...,0]>=xlo[:,None,None])&(point[...,0]<=xhi[:,None,None])
        inside &= (point[...,2]>=zlo[:,None,None]-.0005)&(point[...,2]<=zhi[:,None,None]+.0005)
        finite=torch.isfinite(point).all(-1)
        valid=(hit.any((1,2))&(~hit|(inside&finite)).all((1,2))
               &(xhi>xlo)&(yhi>ylo)&(zhi>=zlo)&torch.isfinite(zhi))
        result[oi]=valid
    return result


def closure_is_monotone(apertures,lengths):
    """Opening is allowed before closure; no reopening once closure starts."""
    apertures=apertures.float().double()
    delta=apertures[:,1:]-apertures[:,:-1]
    active=torch.arange(delta.shape[1],device=delta.device)[None]<lengths[:,None]-1
    closing=((delta>1e-6)&active).long().cumsum(-1)>0
    return torch.isfinite(apertures).all(-1)&~((delta < -1e-6)&closing&active).any(-1)
