"""Cheap outside-clearance preference reusing the existing contact queries.

This is a proposal cost, not a relaxed admission test. Per-jaw normals facing
an aperture-dependent cavity center are exempt. Normals facing away receive
a 10mm soft distance preference. No distance field. Scene preference uses 28 bounded support-point queries per knot.
"""
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.motion_math import _quat_conjugate


def cavity_centers(model):
    value=getattr(model,'_outer_intent_pad_centers',None)
    if value is not None:return value
    fixed=model.fixed_triangles
    fn=torch.cross(fixed[:,1]-fixed[:,0],fixed[:,2]-fixed[:,0],dim=-1)
    keep=fn[:,2]>.9*fn.norm(dim=-1)
    fc=fixed[keep].reshape(-1,3).mean(0)
    q=model.moving_pose(fc.new_zeros(1))[0]
    moving=rotate(q,model.moving_triangles)+model.pivot
    mn=torch.cross(moving[:,1]-moving[:,0],moving[:,2]-moving[:,0],dim=-1)
    keep=mn[:,2]<-.9*mn.norm(dim=-1)
    center=moving[keep].reshape(-1,3).mean(0)
    mc=rotate(_quat_conjugate(q),center-model.pivot)
    if not torch.isfinite(fc).all()or not torch.isfinite(mc).all():raise ValueError('Missing physical inward pad centers')
    value=(fc,mc);model._outer_intent_pad_centers=value
    return value


def outside_weights(model,angles,points,normals):
    """Free inner-facing contact, smoothly prefer distance on exterior faces."""
    fc,mc=cavity_centers(model)
    moving=rotate(model.moving_pose(angles),mc)+model.pivot
    center=(fc+moving)/2
    facing=((center[:,None]-points)*normals).sum(-1)
    return ((.001-facing)/.003).clamp(0,1)


def fit_capture_surface(p,q,a,length,rows,model,lever,opened,closed,*,dt,capacity):
    from gr00t.rl.auto_open.grasp_routes import retime_grasp_knots
    width=33
    indices=((length-1)[:,None].clamp_max(p.shape[1]-1)*torch.linspace(0,1,width,device=p.device,dtype=p.dtype)[None]).round().long()
    points=p.gather(1,indices[...,None].expand(-1,-1,3)).clone()
    quats=q.gather(1,indices[...,None].expand(-1,-1,4)).clone()
    angles=a.gather(1,indices).clone()
    owners=rows[:,None].expand(-1,width).reshape(-1)
    normal=rotate(quats,points.new_tensor([0.,0.,1.]).expand_as(points))
    for _ in range(2):
        fg,mg,fn,mn,contacts=lever.gaps(owners,model,points.reshape(-1,3),quats.reshape(-1,4),angles.reshape(-1),maximum_distance=.03,return_points=True)
        shift=((.001-fg)/fn[:,2].clamp_min(.25)).clamp(0,.03).reshape(len(rows),width)
        shift[:,0]=0;shift[:,-1]=0
        displacement=-shift[...,None]*normal
        points+=displacement
        normals=torch.stack((fn,mn),1)
        weights=outside_weights(model,angles.reshape(-1),contacts,normals)
        gradients=-rotate(quats.reshape(-1,1,4),normals)
        updated=torch.stack((fg,mg),-1)+(gradients*displacement.reshape(-1,1,3)).sum(-1)
        deficit=(.010-updated).clamp_min(0)*weights
        side=deficit.argmax(-1);own=torch.arange(len(side),device=p.device)
        update=.9*deficit[own,side,None]*gradients[own,side]
        update=update.reshape(len(rows),width,3)
        scene=getattr(lever,'outer_scene',None)
        if scene is not None:
            from gr00t.rl.auto_open.outer_scene_preference import propose
            update+=propose(scene,rows,model,points,quats,angles)
        update[:,1:-1]=(update[:,:-2]+2*update[:,1:-1]+update[:,2:])/4
        # Closed-form projection keeps the soft step from decreasing either
        # already-near jaw gap. Opposing contacts do not invite more preload.
        g=gradients.reshape(len(rows),width,2,3)
        near=(updated<.016).reshape(len(rows),width,2)
        gf=g[:,:,0]*near[:,:,0,None];gm=g[:,:,1]*near[:,:,1,None]
        uf=update-((update*gf).sum(-1).clamp_max(0)/gf.square().sum(-1).clamp_min(1e-12))[...,None]*gf
        um=update-((update*gm).sum(-1).clamp_max(0)/gm.square().sum(-1).clamp_min(1e-12))[...,None]*gm
        line=torch.cross(gf,gm,dim=-1)
        ub=line*((line*update).sum(-1)/line.square().sum(-1).clamp_min(1e-12))[...,None]
        candidates=torch.stack((update,uf,um,ub),-2)
        valid=((candidates*gf[...,None,:]).sum(-1)>=-1e-10)&((candidates*gm[...,None,:]).sum(-1)>=-1e-10)
        distance=(candidates-update[...,None,:]).square().sum(-1).masked_fill(~valid,torch.inf)
        selected=distance.argmin(-1)
        update=candidates.gather(-2,selected[...,None,None].expand(*selected.shape,1,3)).squeeze(-2)
        update*= (.015/update.norm(dim=-1).clamp_min(.015))[...,None]
        update[:,0]=0;update[:,-1]=0
        points+=update
    return retime_grasp_knots(points,quats,a[:,0],opened,closed,dt=dt,capacity=capacity,aperture_knots=angles)
