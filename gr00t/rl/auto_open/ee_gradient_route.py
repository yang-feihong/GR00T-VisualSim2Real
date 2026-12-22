"""Small-knot EE trajectory updates with asset-derived full red-region covers.

Only proposals change. Existing original-mesh, contact, IK and follow-up
certificates remain authoritative. Release refinement shares a bounded planning
budget with certification; execution rates and acceptance rules stay unchanged.
"""
import math
import time
import torch
from .gripper_soft_region import GripperSoftRegion
from gr00t.rl.robot_control.motion_math import _quat_multiply,_quat_conjugate

MAX_EVALUATIONS=20
ITERATIONS=MAX_EVALUATIONS-1
KNOTS=9
QUERIES=65
from .gripper_soft_objective import (trajectory_soft_cost,SOFT_OBJECTIVE_SCALE,
                                    EXECUTION_TIME_WEIGHT,IK_WEIGHT,union_distance,distance_penalty)


def nlerp(a,b,u):
    b=torch.where((a*b).sum(-1,keepdim=True)<0,-b,b)
    v=torch.lerp(a,b,u[...,None])
    return v/v.norm(dim=-1,keepdim=True).clamp_min(1e-12)

def optimize_route(p,q,a,length,rows,model,scene,opened,closed,*,dt,capacity,panel_index,guide,iterations=ITERATIONS,grow_output=False,planning_deadline=None):
    """Optimize one fixed-boundary trajectory per owner, at most 20 evaluations.

    Grasp and retract share this objective and update rule; only their existing
    full mesh/contact certificate adapters differ.
    """
    control_knots=KNOTS
    if not 0 <= iterations < MAX_EVALUATIONS:
        raise ValueError("EE optimization allows at most 20 objective evaluations")
    from .grasp_routes import retime_grasp_knots
    n=len(p);device=p.device
    valid=torch.arange(p.shape[1],device=device)[None]<length[:,None]
    anchor=p.masked_fill(~valid[...,None],float('inf')).amin(1).double()
    owner=torch.arange(n,device=device)
    end=p[owner,length-1];end_q=q[owner,length-1]
    def world_knots(local_positions,orientations):
        # Endpoints are fixed optimization constraints, including their actual
        # command representation, not just zero-valued displacement variables.
        world=local_positions.double()+anchor[:,None]
        turns=orientations.double().clone()
        world[:,0],world[:,-1]=p[:,0],end
        turns[:,0],turns[:,-1]=q[:,0],end_q
        return world,turns
    roots,joints,joint_limits=guide.roots,guide.joints,guide.limits
    soft_region=GripperSoftRegion(model,scene,rows,panel_index,lever=guide.lever)
    def original(width):
        t=torch.linspace(0,1,width,device=device)[None]*(length[:,None]-1)
        j=t.long();nextj=torch.minimum(j+1,length[:,None]-1);u=t-j
        batch=torch.arange(n,device=device)[:,None]
        bp=torch.lerp(p[batch,j],p[batch,nextj],u[...,None].double())
        bq=nlerp(q[batch,j],q[batch,nextj],u.double())
        ba=torch.lerp(a[batch,j],a[batch,nextj],u.double())
        return (bp-anchor[:,None]).float(),bq.float(),ba.float()
    queryp,queryq,angles=original(QUERIES)
    aperture_delta=torch.nn.Parameter(torch.zeros(n,control_knots-2,1,device=device))
    # Symmetric endpoint refinement; no release/grasp action phases.
    control_times=p.new_tensor([0.,.03125,.125,.25,.5,.75,.875,.96875,1.])[None].expand(n,-1)
    times=torch.linspace(0,1,QUERIES,device=device)[None].expand(n,-1).contiguous()
    ix=torch.searchsorted(control_times.contiguous(),times,right=True).sub(1).clamp(0,control_knots-2)
    left=control_times.gather(1,ix);right=control_times.gather(1,ix+1)
    u=((times-left)/(right-left)).float()
    def interpolate(value,quaternion=False):
        batch=torch.arange(n,device=device)[:,None]
        first,second,weight=value[batch,ix],value[batch,ix+1],u
        return nlerp(first,second,weight) if quaternion else torch.lerp(first,second,weight[...,None])

    delta=torch.nn.Parameter(torch.zeros(n,control_knots-2,3,device=device));rotation=torch.nn.Parameter(torch.zeros(n,control_knots-2,3,device=device))
    candidates=[]
    position_step=.03
    rotation_step=.20
    best=None;bestcost=p.new_full((n,),float('inf')).float();initial=None
    initial_aperture_gradient=None
    initial_obstacle=None;initial_barrier=None;best_obstacle=None;best_barrier=None;best_feasible=None
    def paths():
        zero=delta.new_zeros(n,1,3)
        move=torch.cat((zero,delta,zero),1);rv=torch.cat((zero,rotation,zero),1)
        theta=rv.norm(dim=-1,keepdim=True)
        dq=torch.cat(((theta*.5).cos(),rv*.5*torch.sinc(theta/(2*math.pi))),-1)
        da=torch.cat((zero[:,:,:1],aperture_delta,zero[:,:,:1]),1)
        return move,dq/dq.norm(dim=-1,keepdim=True),da
    def aperture_path(da):
        from .ee_aperture import single_open_close
        raw=angles+interpolate(da)[...,0]
        return single_open_close(raw,a[:,0].float(),closed.float(),opened.float(),
                                 preserve_future=True)
    def objective(knots,quats,da):
        live_angles=aperture_path(da)
        pp=queryp+interpolate(knots)
        qq=_quat_multiply(interpolate(quats,quaternion=True),queryq)
        # Forward angular difference: all 65 aperture derivatives in one
        # additional original-geometry query, not one query per variable.
        def aperture_distance(wp,wq,wa):
            exact=soft_region.distance(wp,wq,wa.detach())
            step=soft_region.cover.angle_step
            probe=(wa.detach()+step).clamp_max(0)
            probe=torch.where((probe-wa.detach()).abs()>1e-8,probe,
                              torch.maximum(wa.detach()-step,opened[:,None].float()))
            difference=probe-wa.detach()
            with torch.no_grad():
                shifted=soft_region.distance(wp.detach(),wq.detach(),probe)
                angular_gradient=(shifted-exact.detach())/torch.where(difference<0,difference.clamp_max(-1e-12),difference.clamp_min(1e-12))
            return exact+(wa-wa.detach())*angular_gradient
        rp_world,rq_world=world_knots(pp,qq)
        _,target_cost,feasible=guide(rp_world,rq_world,live_angles)
        livep,liveq,livea,livelength=guide.published_values
        gap=union_distance(guide.published_body_gaps,aperture_distance(livep,liveq,livea))
        obstacle=trajectory_soft_cost(distance_penalty(gap),livelength,dt).float()
        # IK is an optimization guide here; the complete path certificate
        # independently decides continuous reachability after retiming.
        from gr00t.rl.robot_control.pose_planning import solve_pose_grid,PLANNING_POSITION_TOLERANCE_M
        from gr00t.rl.robot_control.path_acceptance import prefix_weight,terminal_weight
        with torch.no_grad():
            inverse=solve_pose_grid(rp_world.detach(),rq_world.detach(),roots,joints,joint_limits)
            weight=prefix_weight(rp_world.detach(),rq_world.detach(),.05)
            arrival=terminal_weight(rp_world.detach(),rq_world.detach(),torch.full((n,),QUERIES,device=device,dtype=torch.long),.05)
            pe=inverse.position_error.norm(dim=-1)
            qe=inverse.orientation_error.norm(dim=-1)
            ptol=torch.maximum(torch.full_like(weight,PLANNING_POSITION_TOLERANCE_M),pe[:,:1]*weight)
            ptol=torch.maximum(ptol,pe[:,-1:]*arrival)
            qtol=1e-4+qe[:,:1]*weight+qe[:,-1:]*arrival
        position_residual=(rp_world-inverse.command_position_world).norm(dim=-1)
        relative=_quat_multiply(rq_world,_quat_conjugate(inverse.command_orientation_world_wxyz))
        rotation_residual=relative[...,1:].norm(dim=-1)
        ik_cost=((position_residual-ptol).clamp_min(0).square()+.01*(rotation_residual-qtol).clamp_min(0).square()).mean(-1).float()
        from .joint_route_guidance import smooth_execution_seconds
        barrier=target_cost
        cost=obstacle+target_cost+ik_cost*IK_WEIGHT+(EXECUTION_TIME_WEIGHT/SOFT_OBJECTIVE_SCALE)*smooth_execution_seconds(pp,qq,live_angles,dt)
        velocity=pp
        velocity=velocity[:,1:]-velocity[:,:-1]
        smooth=(velocity[:,1:]-velocity[:,:-1]).square().sum((-1,-2))
        position_weight=.001
        rotation_weight=.00003
        loss=cost*SOFT_OBJECTIVE_SCALE+smooth*.15+delta.square().sum((-1,-2))*position_weight+rotation.square().sum((-1,-2))*rotation_weight+aperture_delta.square().sum((-1,-2))*.00003
        return loss,cost,obstacle,barrier,feasible
    control_dimension=7*(control_knots-2)
    dimension=control_dimension
    from .ee_aperture import GAP_PER_RAD
    aperture_scale=1/(GAP_PER_RAD*GAP_PER_RAD)
    scale=p.new_tensor([1.]*(3*(control_knots-2))+[10.]*(3*(control_knots-2))+[aperture_scale]*(control_knots-2)).float()
    identity=torch.eye(dimension,device=device)[None].expand(n,-1,-1)
    inverse=identity*scale[None,:,None]
    base=None;base_loss=None;base_gradient=None;direction=None
    alpha=torch.ones(n,device=device)
    objective_budget_exhausted=False
    with torch.enable_grad():
        for tick in range(iterations+1):
            delta.grad=None;rotation.grad=None;aperture_delta.grad=None
            knots,quats,da=paths();loss,cost,obstacle,barrier,feasible=objective(knots,quats,da)
            if not torch.isfinite(loss).all():raise RuntimeError('Nonfinite EE optimization loss')
            loss.sum().backward()
            gradient=torch.cat((delta.grad.flatten(1),rotation.grad.flatten(1),aperture_delta.grad.flatten(1)),1)
            if not torch.isfinite(gradient).all():raise RuntimeError('Nonfinite EE optimization gradient')
            if initial_aperture_gradient is None:initial_aperture_gradient=aperture_delta.grad.detach().norm(dim=(-1,-2))
            current=torch.cat((delta.detach().flatten(1),rotation.detach().flatten(1),aperture_delta.detach().flatten(1)),1)
            # Rank with the same regularized objective used by the step rule.
            value=loss.detach()/SOFT_OBJECTIVE_SCALE
            candidates.append((value.clone(),feasible.clone(),knots.detach().clone(),quats.detach().clone(),da.detach().clone(),obstacle.detach().clone(),barrier.detach().clone()))
            if best_feasible is None:improved=value<bestcost
            else:improved=(feasible&(~best_feasible|(value<bestcost)))|(~feasible&~best_feasible&(value<bestcost))
            if initial is None:
                initial=value.clone();initial_obstacle=obstacle.detach().clone();initial_barrier=barrier.detach().clone();best_feasible=feasible.clone()
                best=(knots.detach().clone(),quats.detach().clone(),da.detach().clone());best_obstacle=obstacle.detach().clone();best_barrier=barrier.detach().clone()
            else:
                best=tuple(torch.where(improved[:,None,None],new.detach(),old) for new,old in zip((knots,quats,da),best))
                best_obstacle=torch.where(improved,obstacle.detach(),best_obstacle);best_barrier=torch.where(improved,barrier.detach(),best_barrier)
            bestcost=torch.where(improved,value,bestcost);best_feasible=torch.where(improved,feasible,best_feasible)
            if tick==iterations:break
            if planning_deadline is not None and time.perf_counter()+4.>=planning_deadline:
                objective_budget_exhausted=True
                break
            with torch.no_grad():
                if base is None:
                    accepted=torch.ones(n,device=device,dtype=torch.bool)
                    base=current.clone();base_loss=loss.detach().clone();base_gradient=gradient.detach().clone()
                else:
                    step=current-base
                    accepted=loss.detach()<=base_loss+1.e-4*(base_gradient*step).sum(-1)
                    change=gradient.detach()-base_gradient
                    curvature=(step*change).sum(-1)
                    update=accepted&(curvature>1.e-10)
                    rho=curvature.clamp_min(1.e-10).reciprocal()
                    transform=identity-rho[:,None,None]*step[:,:,None]*change[:,None,:]
                    revised=transform@inverse@transform.transpose(-1,-2)+rho[:,None,None]*step[:,:,None]*step[:,None,:]
                    update &= torch.isfinite(revised).all((-1,-2))
                    inverse=torch.where(update[:,None,None],revised,inverse)
                    base=torch.where(accepted[:,None],current,base)
                    base_loss=torch.where(accepted,loss.detach(),base_loss)
                    base_gradient=torch.where(accepted[:,None],gradient.detach(),base_gradient)
                proposed=-torch.bmm(inverse,base_gradient[:,:,None])[:,:,0]
                # One common trust scaling preserves a descent direction even
                # when inverse curvature couples different control points.
                position=proposed[:,:3*(control_knots-2)].reshape(n,control_knots-2,3)
                orientation=proposed[:,3*(control_knots-2):6*(control_knots-2)].reshape(n,control_knots-2,3)
                aperture_step=proposed[:,6*(control_knots-2):control_dimension]
                ratio=torch.maximum(position.norm(dim=-1).amax(-1)/position_step,
                    torch.maximum(orientation.norm(dim=-1).amax(-1)/rotation_step,aperture_step.abs().amax(-1)/.08)).clamp_min(1)
                proposed=proposed/ratio[:,None]
                fallback=-base_gradient*scale
                fp=fallback[:,:3*(control_knots-2)].reshape(n,control_knots-2,3)
                fr=fallback[:,3*(control_knots-2):6*(control_knots-2)].reshape(n,control_knots-2,3)
                fa=fallback[:,6*(control_knots-2):control_dimension]
                factor=torch.maximum(fp.norm(dim=-1).amax(-1)/position_step,
                    torch.maximum(fr.norm(dim=-1).amax(-1)/rotation_step,fa.abs().amax(-1)/.08)).clamp_min(1)
                fallback=fallback/factor[:,None]
                descending=(proposed*base_gradient).sum(-1)<0
                proposed=torch.where(descending[:,None],proposed,fallback)
                if direction is None:direction=proposed
                else:direction=torch.where(accepted[:,None],proposed,direction)
                # Retain a successful local step size for the nonsmooth return
                # envelope instead of spending the next evaluations re-bracketing
                # the same overlarge trust step. Grasp's existing search is intact.
                growth=(alpha*1.5).clamp_max(1)
                alpha=torch.where(accepted,growth,alpha*.5)
                trial=base+alpha[:,None]*direction
                dp=trial[:,:3*(control_knots-2)].reshape_as(delta)
                dr=trial[:,3*(control_knots-2):6*(control_knots-2)].reshape_as(rotation)
                ad=trial[:,6*(control_knots-2):control_dimension].reshape_as(aperture_delta)
                # Local line-search trust steps bound each move. Do not impose the
                # previous 8cm box around an unnecessarily high seed corridor.
                dr=dr*(math.pi/dr.norm(dim=-1,keepdim=True).clamp_min(math.pi))
                delta.copy_(dp);rotation.copy_(dr);aperture_delta.copy_(ad.clamp(-1.0472,1.0472))
    def materialize(controls):
        knots,quats,da=controls
        densea=aperture_path(da).detach()
        pp=queryp+interpolate(knots)
        qq=_quat_multiply(interpolate(quats,quaternion=True),queryq)
        pp,qq=world_knots(pp,qq)
        return retime_grasp_knots(pp,qq,a[:,0],opened,closed,dt=dt,
            capacity=None if grow_output else capacity,aperture_knots=densea.double(),
            continuous_clock=True)
    # Each environment ranks only its own evaluated iterates. Certification
    # visits unresolved rows, retaining their original scene owner indices.
    values=torch.stack([candidate[0] for candidate in candidates])
    rank=values.argsort(dim=0,stable=True)
    # A surface/IK proposal screen cannot rank a worse soft solution
    # ahead of a lower-cost iterate. Only full certification admits it.
    selected=torch.full((n,),-1,device=device,dtype=torch.long)
    retained=[torch.stack([candidate[i] for candidate in candidates]) for i in range(2,5)]
    # Check candidates strictly by increasing objective, including iteration 0
    # at its ordinary rank. No initial-path certificate or reserved fallback.
    settled=torch.zeros(n,device=device,dtype=torch.bool)
    budget_exhausted=torch.zeros_like(settled)
    last_seconds=.125
    last_work=None
    for depth in range(len(candidates)):
        indices=rank[depth]
        pending=torch.where(~settled)[0]
        if not len(pending):break
        controls=tuple(value[indices,owner] for value in retained)
        trial=materialize(controls)
        work=trial[3][pending].sum().clamp_min(1).item()
        estimate=.25 if last_work is None else max(.25,2*last_seconds*work/last_work)
        if planning_deadline is not None and time.perf_counter()+estimate>=planning_deadline:
            budget_exhausted[~settled]=True
            break
        began=time.perf_counter()
        accepted=guide.certify(*(value[pending] for value in trial),owners=pending)
        last_seconds=time.perf_counter()-began;last_work=work
        good=pending[accepted]
        selected[good]=indices[good];settled[good]=True
    guide.certificate_budget_exhausted=budget_exhausted
    # Success requires an actually certified candidate. Exhausting the budget
    # without one is failure, even when the input path looked usable.
    for field in ('mesh_valid','inverse_checked','inverse_valid'):
        if hasattr(guide,field):getattr(guide,field).copy_(selected>=0)
    take=selected.clamp_min(0)
    good=selected>=0
    best=tuple(torch.where(good[:,None,None],value[take,owner],old)
               for value,old in zip(retained,best))
    bestcost=torch.where(good,values[take,owner],torch.full_like(bestcost,float('inf')))
    obstacles=torch.stack([candidate[5] for candidate in candidates])
    barriers=torch.stack([candidate[6] for candidate in candidates])
    best_obstacle=torch.where(good,obstacles[take,owner],best_obstacle)
    best_barrier=torch.where(good,barriers[take,owner],best_barrier)
    best_feasible=good
    result=materialize(best)
    guide.selected_objective_evaluation=selected
    knots,quats,da=best
    densea=aperture_path(da).detach()
    # Batch export after GPU computation. No per-environment compute/log loop,
    # and no full published trajectory/autograd graph retained in diagnostics.
    chosen_cost=torch.stack(guide.future_clearance_history)[take,owner]
    diagnostics=dict(initial_cost=initial,final_cost=bestcost,
        initial_obstacle_cost=initial_obstacle,final_obstacle_cost=best_obstacle,
        initial_future_handle_clearance_cost=initial_barrier,final_future_handle_clearance_cost=best_barrier,
        initial_aperture_gradient_norm=initial_aperture_gradient,
        max_aperture_control_change_rad=da.abs().amax((-1,-2)),
        max_aperture_path_change_rad=(densea-angles).abs().amax(-1),
        sampled_route_feasible=best_feasible,selected_objective_evaluation=selected,
        full_certificate_attempts=guide.certificate_attempts,
        certificate_budget_exhausted=guide.certificate_budget_exhausted,
        evaluated_costs=values.transpose(0,1),future_handle_clearance_cost=chosen_cost)
    metrics={key:value.detach().cpu().tolist() for key,value in diagnostics.items()}
    metrics.update(optimizer='single_curve_joint_pose_aperture_duration',
        iterations=tick,objective_evaluations=tick+1,knots=control_knots,
        optimization_variables=dimension,red_points=int(soft_region.cover.points.shape[-2]),
        distance_queries='red cuboid triangle SAT',red_cell_m=soft_region.cover.stats['cell_m'],
        objective_budget_exhausted=objective_budget_exhausted)
    scene._ee_gradient_last_metrics=metrics
    guide.published_values=None
    guide.published_body_gaps=None
    return result
