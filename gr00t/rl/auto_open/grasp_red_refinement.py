"""Optimize one grasp curve; uncertified results explicitly fail."""
import torch

from .ee_gradient_route import optimize_route, MAX_EVALUATIONS as REFINEMENT_EVALUATIONS
from .gripper_soft_region import GripperSoftRegion
from .gripper_soft_objective import published_soft_cost


def refine_grasp(p,q,a,length,witness,rows,roots,joints,limits,opened,*,
                 model,scene,lever,center,axis,half,radius,panel_index,dt):
    """One joint-search budget, followed by independent opening refinement.

    The shared optimizer ranks candidates by its complete objective. Final
    published commands must pass all gates; failure never admits the old path.
    Boundaries remain fixed.
    """
    from .joint_grasp import grasp_route_geometry
    from .grasp_connection_search import published_rates_valid
    from .grasp_capture import closure_is_monotone
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid, solve_pose_targets, validate_pose_path
    soft=GripperSoftRegion(model,getattr(lever,'outer_scene',scene),rows,panel_index,lever=lever)
    width=min(p.shape[1],int(length.max()))
    with torch.no_grad():
        before=published_soft_cost(soft,model,lever,p[:,:width],q[:,:width],a[:,:width],length,dt)
    count=len(rows);evaluations=torch.zeros_like(rows)
    aperture_evaluations=torch.zeros_like(rows)
    used=torch.zeros(count,device=rows.device,dtype=torch.bool)
    proposed=before.clone();after=before.clone()
    valid=torch.ones(count,device=rows.device,dtype=torch.bool)
    pending=torch.where(before>0)[0]
    valid[pending]=False
    if len(pending):
        from .joint_route_guidance import GraspGuide
        end=(length[pending]-1).long()
        guide=GraspGuide(model,scene,scene,lever,rows[pending],opened[pending],a[pending,end],dt,
            roots[pending],joints[pending],limits,
            center=center[pending],axis=axis[pending],half=half[pending],radius=radius[pending],
            witness=witness[pending],reference_length=length[pending])
        pp,qq,aa,ll=optimize_route(p[pending],q[pending],a[pending],length[pending],
            rows[pending],model,getattr(lever,'outer_scene',scene),opened[pending],
            a[pending,end],dt=dt,capacity=p.shape[1],panel_index=panel_index,
            iterations=REFINEMENT_EVALUATIONS-1,guide=guide)
        evaluations[pending]=guide.main_objective_evaluations
        aperture_evaluations[pending]=guide.aperture_objective_evaluations
        width=min(pp.shape[1],int(ll.max()))
        with torch.no_grad():
            value=published_soft_cost(soft.select(pending),model,lever,pp[:,:width],qq[:,:width],aa[:,:width],ll.clamp_max(width),dt)
        proposed[pending]=value
        good=(ll>0)&(ll<=p.shape[1])&torch.isfinite(value)
        end=(ll-1).clamp(0,pp.shape[1]-1)
        batch=torch.arange(len(pending),device=p.device)
        oldend=length[pending]-1
        for trial,original in ((pp,p[pending]),(qq,q[pending])):
            good &= (trial[:,0]==original[:,0]).all(-1)
            good &= (trial[batch,end]==original[batch,oldend]).all(-1)
        good &= (aa[:,0]==a[pending,0])&(aa[batch,end]==a[pending,oldend])
        good &= guide.mesh_valid & guide.inverse_valid
        good &= published_rates_valid(pp,qq,aa,ll,dt=dt)&closure_is_monotone(aa,ll)
        candidates=torch.where(good)[0]
        if len(candidates):
            owner=pending[candidates]
            mask=torch.arange(pp.shape[1],device=p.device)[None]<(ll[candidates]-1)[:,None]
            clear,_=grasp_route_geometry(model,scene,rows[owner],pp[candidates],qq[candidates],aa[candidates],
                center[owner],axis[owner],half[owner],radius[owner],ll[candidates],dt,
                lever=lever,query_mask=mask)
            clear=clear.all(-1);candidates=candidates[clear];mask=mask[clear]
        if len(candidates):
            owner=pending[candidates]
            # Reuse the old inverse branch as seeds only; solve and validate
            # every exact new reference with the unchanged dense standards.
            tick=torch.arange(pp.shape[1],device=p.device)[None]
            t=tick.to(witness.dtype)/(ll[candidates,None]-1).clamp_min(1)*(length[owner,None]-1)
            i=t.long().clamp(0,p.shape[1]-1);j=(i+1).clamp_max(p.shape[1]-1)
            batch=torch.arange(len(owner),device=p.device)[:,None]
            seeds=torch.lerp(witness[owner][batch,i],witness[owner][batch,j],(t-i)[...,None])
            initial=solve_pose_targets(pp[candidates,0],qq[candidates,0],
                base_position_world=roots[owner,:3],base_orientation_world_xyzw=roots[owner][:,[4,5,6,3]],
                initial_arm_joint_positions=joints[owner],joint_limits=limits).arm_joint_positions
            seeds=torch.where(torch.isfinite(seeds).all(-1,keepdim=True),seeds,initial[:,None])
            seeds[:,0]=initial
            query=mask.clone();query[torch.arange(len(owner),device=p.device),ll[candidates]-1]=True
            inverse=solve_pose_grid(pp[candidates],qq[candidates],roots[owner],initial,limits,
                sample_seeds=seeds,query_mask=query)
            okay,_=validate_pose_path(pp[candidates],qq[candidates],ll[candidates],roots[owner],initial,limits,
                checked_mask=mask,start_residual_fade_m=.05,terminal_residual_fade_m=.05,
                inverse_result=inverse,sample_seeds=seeds,max_joint_step_rad=3*dt)
            accepted=candidates[okay];owners=pending[accepted]
            p[owners],q[owners],a[owners],length[owners]=pp[accepted],qq[accepted],aa[accepted],ll[accepted]
            values=inverse.arm_joint_positions[okay]
            terminal=values[torch.arange(len(owners),device=p.device),length[owners]-1]
            padding=torch.arange(p.shape[1],device=p.device)[None]>=length[owners,None]
            witness[owners]=torch.where(padding[...,None],terminal[:,None],values)
            used[owners]=True;valid[owners]=True;after[owners]=value[accepted]
    return p,q,a,length,witness,dict(before=before,proposed=proposed,after=after,
                                    used=used,valid=valid,evaluations=evaluations,
                                    aperture_evaluations=aperture_evaluations)
