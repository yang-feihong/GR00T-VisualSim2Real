"""Physical jaw collider access; wall policy belongs only to start placement."""
import torch


def edge_fixed_surfaces(collision, reference):
    """Only the deployed fixed-finger convex parts may touch the chosen wall."""
    if hasattr(collision,'_edge_fixed_surfaces'):return collision._edge_fixed_surfaces
    from pxr import Usd,UsdPhysics,UsdGeom
    from gr00t.rl.utils.b2z1_asset import ROBOT_USD
    from gr00t.rl.auto_open.geometry import _read_collider_points,ROBOT_COLLIDER_SPECS
    from gr00t.rl.envs.door.b2z1_reset_geometry import _arm_offset_tensors
    stage=Usd.Stage.Open(str(ROBOT_USD));body=next(p for p in stage.Traverse() if p.GetName()=='link06')
    tokens=next(tokens for _,name,tokens in ROBOT_COLLIDER_SPECS if name=='fixed_finger')
    guarded=tuple(str(p.GetPath()).lower() for p in Usd.PrimRange(body,Usd.TraverseInstanceProxies()) if '/collisions/' in str(p.GetPath()).lower() and (p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Cube)) and not any(t.lower() in str(p.GetPath()).lower() for t in tokens))
    offsets=_arm_offset_tensors(reference.dtype,reference.device);shift=offsets[7]+offsets[8];rotation=reference.new_tensor([[1,0,0],[0,0,1],[0,-1,0]])
    clouds=[]
    for names in (tokens,guarded):
        geom=_read_collider_points(stage,body,names)
        points=reference.new_tensor(geom.points_body)
        clouds.append(torch.unique((points-shift)@rotation,dim=0))
    collision._edge_fixed_surfaces=tuple(clouds)
    return collision._edge_fixed_surfaces


def moving_orientation(q,aperture):
    from gr00t.rl.auto_open.motion_math import _quat_multiply
    delta=torch.pi/3-aperture
    rot=torch.stack(((delta/2).cos(),delta*0,(delta/2).sin(),delta*0),-1)
    return _quat_multiply(q,rot)


def edge_entry_measurement(state,points,mask,opening,moving_wall):
    """Measure the actual declared jaw's depth, never the other jaw's tip."""
    from gr00t.rl.pick.insertion import tool_cloud,axial_entry_metrics
    from gr00t.rl.pick.pocket import jaw_distal_limits
    local,relative=tool_cloud(state,points,mask)
    near=relative[:,0]+local[...,0].masked_fill(~mask,torch.inf).amin(-1)
    extent=local[...,0].masked_fill(~mask,-torch.inf).amax(-1)-local[...,0].masked_fill(~mask,torch.inf).amin(-1)
    tips=jaw_distal_limits(opening)
    tip=torch.where(moving_wall,tips[:,1],tips[:,0])
    entry,_,minimum=axial_entry_metrics(near,near+extent,tip)
    return entry,minimum
