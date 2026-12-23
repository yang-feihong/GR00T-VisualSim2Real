"""Small-knot EE trajectory updates with asset-derived full red-region covers.

Only proposals change. Existing original-mesh, contact, IK and follow-up
certificates remain authoritative. Execution rates and acceptance rules stay
unchanged.
"""
import math
import torch
from .gripper_soft_region import GripperObjectSoftRegions as GripperSoftRegion
from .route_progress import monotone_progress, sample_progress
from .aperture_refinement import (contract_opening, trim_opening_peak,
                                 opening_measures, subordinate_improvement,
                                 opening_timing_steps)
from gr00t.rl.robot_control.motion_math import _quat_multiply,_quat_conjugate

MAX_EVALUATIONS=20
APERTURE_REFINEMENT_EVALUATIONS=8
ITERATIONS=MAX_EVALUATIONS-1
KNOTS=9
QUERIES=65
PROGRESS_STEP=1/(KNOTS-1)
from .gripper_soft_objective import (trajectory_soft_cost,SOFT_OBJECTIVE_SCALE,
                                    EXECUTION_TIME_WEIGHT,IK_WEIGHT,union_distance,distance_penalty)


def nlerp(a,b,u):
    b=torch.where((a*b).sum(-1,keepdim=True)<0,-b,b)
    v=torch.lerp(a,b,u[...,None])
    return v/v.norm(dim=-1,keepdim=True).clamp_min(1e-12)

def optimize_route(p,q,a,length,rows,model,scene,opened,closed,*,dt,capacity,panel_index,guide,iterations=ITERATIONS,grow_output=False,aperture_evaluations=APERTURE_REFINEMENT_EVALUATIONS):
    """Joint search and independently bounded subordinate opening refinement.

    Grasp and retract share this objective and update rule; only their existing
    full mesh/contact certificate adapters differ.
    """
    control_knots=KNOTS
    if not 0 <= iterations < MAX_EVALUATIONS:
        raise ValueError("EE optimization allows at most 20 objective evaluations")
    if not isinstance(aperture_evaluations,int) or aperture_evaluations<0:
        raise ValueError('Nonnegative integer aperture evaluation limit required')
    from .grasp_routes import retime_grasp_knots
    n=len(p);device=p.device
    guide.publication_capacity=capacity
    valid=torch.arange(p.shape[1],device=device)[None]<length[:,None]
    anchor=p.masked_fill(~valid[...,None],float('inf')).amin(1).double()
    owner=torch.arange(n,device=device)
    end=p[owner,length-1];end_q=q[owner,length-1]
    def world_knots(local_positions,orientations):
        # Endpoints are fixed optimization constraints, including their actual
        # command representation, not just zero-valued displacement variables.
        # Subtract the same local representation before adding the command
        # start. Frozen prefix coordinates then remain bit-exact, including
        # when a float control curve is evaluated at a double world origin.
        world=(local_positions.double()-queryp[:,:1].double())+p[:,:1].double()
        turns=orientations.double().clone()
        world[:,0],world[:,-1]=p[:,0],end
        turns[:,0],turns[:,-1]=q[:,0],end_q
        return world,turns
    roots,joints,joint_limits=guide.roots,guide.joints,guide.limits
    # Endpoint and release-panel allowances apply to hard acceptance only.
    soft_region=GripperSoftRegion(model,scene,rows,None,lever=guide.lever)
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
    pose_progress=torch.nn.Parameter(torch.zeros_like(aperture_delta))
    aperture_progress=torch.nn.Parameter(torch.zeros_like(aperture_delta))
    aperture_contraction=torch.nn.Parameter(torch.zeros(n,1,1,device=device))
    aperture_peak_trim=torch.zeros_like(aperture_contraction)
    releasing=getattr(guide,'in_place_release',False)
    release_progress=torch.nn.Parameter(torch.zeros(n,1,1,device=device))
    initial_release_progress=getattr(guide,'initial_release_progress',p.new_zeros(n)).float()[:,None]
    # Pose and aperture have independent monotone progress. Their order is
    # optimized; neither stage is assigned a hard-coded open/move phase.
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
    best_avoidance=bestcost.clone()
    initial_aperture_gradient=None
    initial_obstacle=None;initial_barrier=None;best_obstacle=None;best_barrier=None;best_feasible=None
    def paths():
        zero=delta.new_zeros(n,1,3)
        move=torch.cat((zero,delta,zero),1);rv=torch.cat((zero,rotation,zero),1)
        theta=rv.norm(dim=-1,keepdim=True)
        dq=torch.cat(((theta*.5).cos(),rv*.5*torch.sinc(theta/(2*math.pi))),-1)
        da=torch.cat((zero[:,:,:1],aperture_delta,zero[:,:,:1]),1)
        return move,dq/dq.norm(dim=-1,keepdim=True),da,pose_progress,aperture_progress,aperture_contraction,aperture_peak_trim,release_progress
    def aperture_path(da,progress,contraction,peak_trim):
        from .ee_aperture import single_open_close
        raw=sample_progress((angles+interpolate(da)[...,0])[...,None],
            monotone_progress(progress,control_times,interpolate))[...,0]
        aperture=single_open_close(raw,a[:,0].float(),closed.float(),opened.float(),
                                   preserve_future=True)
        aperture=contract_opening(aperture,closed.float(),contraction)
        aperture=trim_opening_peak(aperture,closed.float(),peak_trim)
        return torch.cat((a[:,:1].float(),aperture[:,1:-1],closed[:,None].float()),-1)
    def curve(knots,quats,da,pose_clock,aperture_clock,contraction,peak_trim,phase):
        progress=monotone_progress(pose_clock,control_times,interpolate)
        pp=sample_progress(queryp+interpolate(knots),progress)
        qq=sample_progress(_quat_multiply(interpolate(quats,quaternion=True),queryq),
                           progress,quaternion=True)
        if releasing:
            fraction=(initial_release_progress+phase[:,:,0]).clamp(0,1)
            moving=((progress-fraction)/(1-fraction).clamp_min(1e-6)).clamp(0,1)
            moved=sample_progress(queryp+interpolate(knots),moving)
            pp=torch.cat((moved[...,:2],pp[...,2:]),-1)
            qq=sample_progress(_quat_multiply(interpolate(quats,quaternion=True),queryq),
                               moving,quaternion=True)
            qq=torch.where((moving==0)[...,None],q[:,:1].double(),qq.double())
        return pp,qq,aperture_path(da,aperture_clock,contraction,peak_trim)
    def objective(knots,quats,da,pose_clock,aperture_clock,contraction,peak_trim,phase):
        pp,qq,live_angles=curve(knots,quats,da,pose_clock,aperture_clock,contraction,peak_trim,phase)
        # Forward angular difference: all 65 aperture derivatives in one
        # additional original-geometry query, not one query per variable.
        def aperture_distance(wp,wq,wa):
            def distance(x,y,z):
                if hasattr(soft_region,'distance_active'):
                    return soft_region.distance_active(x,y,z,livelength)
                return soft_region.distance(x,y,z)
            exact=distance(wp,wq,wa.detach())
            step=soft_region.cover.angle_step
            probe=(wa.detach()+step).clamp_max(0)
            probe=torch.where((probe-wa.detach()).abs()>1e-8,probe,
                              torch.maximum(wa.detach()-step,opened[:,None].float()))
            difference=probe-wa.detach()
            if exact.ndim>wa.ndim:difference=difference[...,None]
            with torch.no_grad():
                shifted=distance(wp.detach(),wq.detach(),probe)
                angular_gradient=torch.where(torch.isfinite(exact),
                    (shifted-exact.detach())/torch.where(difference<0,difference.clamp_max(-1e-12),difference.clamp_min(1e-12)),0.)
            angular_change=wa-wa.detach()
            if exact.ndim>wa.ndim:angular_change=angular_change[...,None]
            return exact+angular_change*angular_gradient
        rp_world,rq_world=world_knots(pp,qq)
        _,target_cost,feasible=guide(rp_world,rq_world,live_angles)
        livep,liveq,livea,livelength=guide.published_values
        gap=aperture_distance(livep,liveq,livea)
        if gap.ndim>livea.ndim:
            target=soft_region.target_object
            if target is not None:
                gap=torch.stack([torch.minimum(gap[...,i],guide.published_body_gaps.amin(-1))
                    if i==target else gap[...,i] for i in range(gap.shape[-1])],-1)
            penalties=distance_penalty(gap).sum(-1)
            if releasing and target is not None:
                # Optimize the user's existing separation-at-departure
                # constraint as well as checking it. Pure time exposure can
                # otherwise favor immediate XY escape while still gripping.
                # This is a constraint merit term, not another collision gate
                # or an endpoint/panel exemption from the ordinary soft cost.
                boundary=guide.release_phase_samples.clamp(0,livep.shape[1]-1)
                target_cost=target_cost+distance_penalty(gap[owner,boundary,target])
        else:
            gap=union_distance(guide.published_body_gaps,gap)
            penalties=distance_penalty(gap)
        obstacle=trajectory_soft_cost(penalties,livelength,dt).float()
        # IK is an optimization guide here; the complete path certificate
        # independently decides continuous reachability after retiming.
        from gr00t.rl.robot_control.pose_planning import solve_pose_grid,PLANNING_POSITION_TOLERANCE_M
        from gr00t.rl.robot_control.path_acceptance import prefix_weight,terminal_weight
        with torch.no_grad():
            reference={}
            if hasattr(guide,'reference_positions'):
                reference['sample_seeds']=guide.inverse_seeds(rp_world.detach(),
                    torch.full((n,),QUERIES,device=device,dtype=torch.long),owner,q=rq_world.detach())
            inverse=solve_pose_grid(rp_world.detach(),rq_world.detach(),roots,joints,joint_limits,**reference)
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
        execution_seconds=smooth_execution_seconds(pp,qq,live_angles,dt)
        cost=obstacle+target_cost+ik_cost*IK_WEIGHT+(EXECUTION_TIME_WEIGHT/SOFT_OBJECTIVE_SCALE)*execution_seconds
        velocity=pp
        velocity=velocity[:,1:]-velocity[:,:-1]
        smooth=(velocity[:,1:]-velocity[:,:-1]).square().sum((-1,-2))
        position_weight=.001
        rotation_weight=.00003
        loss=cost*SOFT_OBJECTIVE_SCALE+smooth*.15+delta.square().sum((-1,-2))*position_weight+rotation.square().sum((-1,-2))*rotation_weight+aperture_delta.square().sum((-1,-2))*.00003
        primary=torch.stack((obstacle,target_cost,ik_cost,execution_seconds,smooth,
            delta.square().sum((-1,-2)),rotation.square().sum((-1,-2)),
            aperture_delta.square().sum((-1,-2))),-1).detach()
        opening=opening_measures(livea,livelength,dt).float().detach()
        return loss,cost,obstacle,barrier,feasible,primary,opening
    parameters=(delta,rotation,aperture_delta,pose_progress,aperture_progress)+((release_progress,) if releasing else ())+ (aperture_contraction,)
    spatial_dimension=7*(control_knots-2)
    dimension=9*(control_knots-2)+1+int(releasing)
    from .ee_aperture import GAP_PER_RAD
    scale=p.new_tensor([1.]*(3*(control_knots-2))+[10.]*(3*(control_knots-2))+
        [1/(GAP_PER_RAD*GAP_PER_RAD)]*(control_knots-2)+[10.]*(2*(control_knots-2))+([10.] if releasing else [])+[1.]).float()
    identity=torch.eye(dimension,device=device)[None].expand(n,-1,-1)
    inverse=identity*scale[None,:,None]
    base=None;base_loss=None;base_gradient=None
    channel=torch.zeros(n,device=device,dtype=torch.long)
    tried=torch.zeros(n,6,device=device,dtype=torch.bool)
    step_sizes=torch.ones(n,16,device=device)
    coordinates=torch.arange(dimension,device=device)
    k=control_knots-2
    blocks=torch.stack((torch.ones_like(coordinates,dtype=torch.bool),
        (coordinates>=8*k)&(coordinates<9*k),((coordinates>=7*k)&(coordinates<8*k))|((coordinates==9*k)&releasing),
        ((coordinates>=6*k)&(coordinates<7*k))|(coordinates==dimension-1),coordinates<3*k,
        (coordinates>=3*k)&(coordinates<6*k)))
    # Bidirectional channel-clock polls also reach timing changes whose
    # local derivative vanishes in currently clear/constant-aperture spans.
    # These are progress-space directions, not prescribed robot actions.
    evaluated_channels=[]
    incumbent_updates=[]
    exploration_updates=[]
    selected=torch.full((n,),-1,device=device,dtype=torch.long)
    diagnostic_cost=bestcost.clone()
    diagnostic_avoidance=bestcost.clone()
    diagnostic_selected=torch.zeros(n,device=device,dtype=torch.long)
    diagnostic_best=None
    best_vector=None
    best_gradient=None
    best_primary=None;best_opening=None
    primary_history=[];opening_history=[];refinement_updates=[]

    def materialize(controls):
        pp,qq,densea=curve(*controls)
        pp,qq=world_knots(pp,qq)
        retime=getattr(guide,'retime',retime_grasp_knots)
        return retime(pp,qq,a[:,0],opened,closed,dt=dt,
            capacity=None if grow_output else capacity,aperture_knots=densea.double(),
            continuous_clock=True)

    def bounded_step(proposed):
        count=len(proposed)
        position=proposed[:,:3*(control_knots-2)].reshape(count,control_knots-2,3)
        orientation=proposed[:,3*(control_knots-2):6*(control_knots-2)].reshape_as(position)
        aperture_step=proposed[:,6*(control_knots-2):spatial_dimension]
        progress_step=proposed[:,spatial_dimension:-1]
        ratio=torch.maximum(position.norm(dim=-1).amax(-1)/position_step,
            torch.maximum(orientation.norm(dim=-1).amax(-1)/rotation_step,
            torch.maximum(aperture_step.abs().amax(-1)/.08,
                          torch.maximum(progress_step.abs().amax(-1),proposed[:,-1].abs())/PROGRESS_STEP))).clamp_min(1)
        return proposed/ratio[:,None]

    def progress_polls(base):
        # Recompute around the accepted base: repeated opening advances must
        # stop at the current aperture peak, rather than shifting closure.
        zero=base.new_zeros(n,1,1)
        aperture=base[:,6*k:7*k,None]
        raw=angles+interpolate(torch.cat((zero,aperture,zero),1))[...,0]
        raw=torch.maximum(raw.clamp_max(0),opened[:,None].to(raw))
        peak=raw.argmin(-1).to(base)/(QUERIES-1)
        offsets=base[:,8*k:9*k,None]
        clock=control_times.to(base)+torch.cat((zero,offsets,zero),1)[...,0]
        canonical=clock.clamp(0,1).cummax(-1).values[:,1:-1]
        current=clock[:,1:-1]
        before=canonical<peak[:,None];after=canonical>peak[:,None]
        forward_open=(peak[:,None]-canonical).clamp(0,PROGRESS_STEP)*before
        backward_open=canonical.clamp(0,PROGRESS_STEP)*before
        forward_close=(1-canonical).clamp(0,PROGRESS_STEP)*after
        backward_close=(canonical-peak[:,None]).clamp(0,PROGRESS_STEP)*after
        correction=canonical-current
        polls=base.new_zeros(n,8,dimension)
        polls[:,0,8*k:9*k]=correction+forward_open
        polls[:,1,8*k:9*k]=correction-backward_open
        polls[:,2,8*k:9*k]=correction+forward_close
        polls[:,3,8*k:9*k]=correction-backward_close
        polls[:,4,7*k:8*k]=PROGRESS_STEP
        polls[:,5,7*k:8*k]=-PROGRESS_STEP
        polls[:,6,7*k:8*k]=-forward_open
        polls[:,6,8*k:9*k]=correction+forward_open
        polls[:,7,7*k:8*k]=backward_open
        polls[:,7,8*k:9*k]=correction-backward_open
        return polls

    with torch.enable_grad():
        for tick in range(iterations+1):
            for parameter in parameters:parameter.grad=None
            controls=paths()
            loss,cost,obstacle,barrier,_,primary,opening=objective(*controls)
            if not torch.isfinite(loss).all():raise RuntimeError('Nonfinite EE optimization loss')
            loss.sum().backward()
            # The next search/certificate needs only small control vectors.
            # Release the published soft-query graph before full checking.
            guide.published_values=None
            guide.published_body_gaps=None
            gradient=torch.cat([parameter.grad.flatten(1) for parameter in parameters],1)
            # The extra coherent contraction is a bounded polling coordinate.
            # Keep its units out of the spatial BFGS metric; aperture controls
            # and both clocks retain their ordinary joint gradients.
            gradient[:,-1]=0
            if not torch.isfinite(gradient).all():raise RuntimeError('Nonfinite EE optimization gradient')
            if initial_aperture_gradient is None:initial_aperture_gradient=aperture_delta.grad.detach().norm(dim=(-1,-2))
            current=torch.cat([parameter.detach().flatten(1) for parameter in parameters],1)
            value=loss.detach()/SOFT_OBJECTIVE_SCALE
            detached=tuple(control.detach().clone() for control in controls)
            with torch.no_grad():
                # Maintain an admitted incumbent independently of the smooth
                # exploratory chain. Failed trials may inform exploration,
                # but cannot replace the incumbent used by clock searches.
                feasible=torch.zeros(n,device=device,dtype=torch.bool)
                eligible=(obstacle.detach()<best_avoidance)|((obstacle.detach()==best_avoidance)&(value<bestcost))
                pending=torch.where(eligible)[0]
                if len(pending):
                    trial=materialize(detached)
                    feasible[pending]=guide.certify(*(part[pending] for part in trial),owners=pending)
                candidates.append((value.clone(),feasible.clone(),*detached,
                                   obstacle.detach().clone(),barrier.detach().clone()))
                evaluated_channels.append(channel.clone())
                if initial is None:
                    initial=value.clone();initial_obstacle=obstacle.detach().clone()
                    initial_barrier=barrier.detach().clone()
                    best=detached;diagnostic_best=detached
                    best_vector=current.clone()
                    best_gradient=gradient.detach().clone()
                improved=feasible&eligible
                incumbent_updates.append(improved.clone())
                best=tuple(torch.where(improved[:,None,None],new,old)
                           for new,old in zip(detached,best))
                best_vector=torch.where(improved[:,None],current,best_vector)
                best_gradient=torch.where(improved[:,None],gradient.detach(),best_gradient)
                if best_primary is None:
                    best_primary=primary.clone();best_opening=opening.clone()
                best_primary=torch.where(improved[:,None],primary,best_primary)
                best_opening=torch.where(improved[:,None],opening,best_opening)
                primary_history.append(primary.clone());opening_history.append(opening.clone())
                refinement_updates.append(torch.zeros_like(improved))
                bestcost=torch.where(improved,value,bestcost)
                best_avoidance=torch.where(improved,obstacle.detach(),best_avoidance)
                selected=torch.where(improved,torch.full_like(selected,tick),selected)
                diagnostic=(obstacle.detach()<diagnostic_avoidance)|((obstacle.detach()==diagnostic_avoidance)&(value<diagnostic_cost))
                diagnostic_best=tuple(torch.where(diagnostic[:,None,None],new,old)
                                      for new,old in zip(detached,diagnostic_best))
                diagnostic_cost=torch.where(diagnostic,value,diagnostic_cost)
                diagnostic_avoidance=torch.where(diagnostic,obstacle.detach(),diagnostic_avoidance)
                diagnostic_selected=torch.where(diagnostic,torch.full_like(diagnostic_selected,tick),diagnostic_selected)
                if base is None:
                    accepted=torch.ones(n,device=device,dtype=torch.bool)
                    base=current.clone();base_loss=loss.detach().clone()
                    base_gradient=gradient.detach().clone()
                else:
                    step=current-base
                    armijo=loss.detach()<=base_loss+1.e-4*(base_gradient*step).sum(-1)
                    # Exploratory steps use objective descent, including before
                    # a feasible incumbent exists. Rejected-sample counts do
                    # not override this objective or force a restart.
                    polling=(channel>=6)&(channel!=15)
                    restarting=channel==15
                    accepted=armijo&(~polling|feasible|(selected<0))
                    change=gradient.detach()-base_gradient
                    curvature=(step*change).sum(-1)
                    update=accepted&(curvature>1.e-10)&~restarting
                    rho=curvature.clamp_min(1.e-10).reciprocal()
                    transform=identity-rho[:,None,None]*step[:,:,None]*change[:,None,:]
                    revised=transform@inverse@transform.transpose(-1,-2)+rho[:,None,None]*step[:,:,None]*step[:,None,:]
                    update &= torch.isfinite(revised).all((-1,-2))
                    inverse=torch.where(update[:,None,None],revised,inverse)
                    inverse=torch.where(restarting[:,None,None],identity*scale[None,:,None],inverse)
                    base=torch.where(accepted[:,None],current,base)
                    base_loss=torch.where(accepted,loss.detach(),base_loss)
                    base_gradient=torch.where(accepted[:,None],gradient.detach(),base_gradient)
                exploration_updates.append(accepted.clone())
                if tick==iterations:break
                proposed=bounded_step(-torch.bmm(inverse,base_gradient[:,:,None])[:,:,0])
                fallback=bounded_step(-base_gradient*scale)
                proposed=torch.where(((proposed*base_gradient).sum(-1)<0)[:,None],proposed,fallback)
                # Failure of a coupled step need not shrink every channel.
                # Rank independent channel directions by their predicted
                # reduction, then try another direction from the exploratory
                # base. Clock polls use the separate admitted incumbent.
                partial=-base_gradient[:,None]*scale[None,None]*blocks[None]
                partial=bounded_step(partial.reshape(-1,dimension)).reshape(n,6,dimension)
                partial[:,0]=proposed
                poll_base=torch.where((selected>=0)[:,None],best_vector,base)
                # Spatial/aperture descent must also revisit the admitted
                # incumbent. Otherwise a cheaper colliding exploratory chain
                # permanently owns all gradient evaluations, leaving only
                # timing changes available around the executable solution.
                admitted_gradient=torch.where((selected>=0)[:,None],best_gradient,base_gradient)
                admitted_step=bounded_step(-torch.bmm(inverse,admitted_gradient[:,:,None])[:,:,0])
                admitted_fallback=bounded_step(-admitted_gradient*scale)
                admitted_step=torch.where(((admitted_step*admitted_gradient).sum(-1)<0)[:,None],
                    admitted_step,admitted_fallback)
                wide=poll_base.new_zeros(n,dimension)
                at=(control_times[:,1:-1]*(QUERIES-1)).long()
                wide[:,6*k:7*k]=opened[:,None].float()-angles.gather(1,at)-poll_base[:,6*k:7*k]
                partial=torch.cat((partial,progress_polls(poll_base),admitted_step[:,None],wide[:,None]),1)
                previous=step_sizes[owner,channel]
                successful=torch.where(channel>=6,improved,accepted)
                step_sizes[owner,channel]=torch.where(successful,(previous*1.5).clamp_max(1),previous*.5)
                tried=torch.where(accepted[:,None],torch.zeros_like(tried),tried)
                gradient_rows=torch.where(channel<6)[0]
                tried[gradient_rows,channel[gradient_rows]]|=~accepted[gradient_rows]
                tried=torch.where(tried.all(-1,keepdim=True),torch.zeros_like(tried),tried)
                predicted=-(partial[:,:6]*base_gradient[:,None]).sum(-1)
                next_channel=predicted.masked_fill(tried,-torch.inf).argmax(-1)
                channel=torch.where(channel>=6,torch.zeros_like(channel),
                                    torch.where(accepted,channel,next_channel))
                # A flat/unreliable local timing derivative cannot indefinitely
                # starve a clock direction. Interleave signed clock polls with
                # gradient updates, within the SAME objective-evaluation cap.
                if tick%2==1:
                    poll=tick//2
                    channel=(torch.full_like(channel,6+poll) if poll<8 else
                        torch.where(selected>=0,torch.full_like(channel,14),channel))
                elif tick%4==0:
                    channel=torch.where(selected>=0,torch.full_like(channel,14),channel)
                if tick==0:channel=torch.full_like(channel,15)
                zero_poll=partial[owner,channel].abs().amax(-1)==0
                fallback_channel=torch.where(selected>=0,torch.full_like(channel,14),torch.zeros_like(channel))
                channel=torch.where(zero_poll,fallback_channel,channel)
                direction=partial[owner,channel]
                origin=torch.where((channel>=6)[:,None],poll_base,base)
                trial=origin+step_sizes[owner,channel,None]*direction
                offset=0
                for parameter in parameters:
                    size=parameter[0].numel()
                    parameter.copy_(trial[:,offset:offset+size].reshape_as(parameter))
                    offset+=size
                rotation.mul_(math.pi/rotation.norm(dim=-1,keepdim=True).clamp_min(math.pi))
                aperture_delta.clamp_(-1.0472,1.0472)
                pose_progress.clamp_(-1,1);aperture_progress.clamp_(-1,1)
                release_progress.clamp_(-1,1)
                aperture_contraction.clamp_(0,1)

    main_evaluations=tick+1
    main_selected=selected.clone()
    main_cost=bestcost.clone()
    main_primary=best_primary.clone();main_opening=best_opening.clone()
    aperture_count=0
    # This budget is independent of the twenty joint-search evaluations.
    # Keep the admitted pose curve; aperture amplitude and its progress may
    # change anywhere along it. Retiming still couples all command channels.
    # There is no prescribed stop, closing waypoint, or closing interval.
    if aperture_evaluations and (selected>=0).any():
        with torch.no_grad():
            offset=0
            for parameter in parameters:
                size=parameter[0].numel()
                parameter.copy_(best_vector[:,offset:offset+size].reshape_as(parameter))
                offset+=size
            opening_steps=torch.ones(n,5,device=device)
            timing_failures=torch.zeros(n,2,device=device,dtype=torch.long)
            brackets=p.new_tensor([1.,1.5,.5,.25]).float()
            retry_window=torch.ones(n,device=device,dtype=torch.bool)
            for opening_tick in range(aperture_evaluations):
                # Give both timing edges their own opportunity and step size.
                # A rejected opening delay says nothing about earlier closure,
                # or vice versa; never couple their acceptance/backtracking.
                # Reserve opportunities for both independent timing edges
                # inside the same eight-evaluation opening budget. Repeated
                # plateau trims retain the escape ramp while reducing width.
                mode=(2,4,0,2,4,1,1,3)[opening_tick%8]
                trim_instead=(~retry_window) if opening_tick%8==4 else torch.zeros_like(retry_window)
                trial=list(control.clone() for control in best)
                step=opening_steps[:,mode]*PROGRESS_STEP
                if mode==0:
                    trial[5]=(trial[5]+step[:,None,None]).clamp(0,1)
                elif mode==2:
                    trial[6]=(trial[6]+step[:,None,None]).clamp(0,1)
                elif mode==4:
                    raw=angles+interpolate(best[2])[...,0]
                    raw=torch.maximum(raw.clamp_max(0),opened[:,None].to(raw))
                    peak_mask=raw==raw.amin(-1,keepdim=True)
                    indices=torch.arange(QUERIES,device=device)[None].expand(n,-1)
                    centre=(indices.masked_fill(~peak_mask,QUERIES).amin(-1)+
                        indices.masked_fill(~peak_mask,-1).amax(-1)).to(raw)/(2*(QUERIES-1))
                    canonical=(control_times[:,1:-1].to(raw)+best[4][...,0]).clamp(0,1).cummax(-1).values
                    trial[4]=(best[4]+((canonical-centre[:,None])*step[:,None])[...,None]).clamp(-1,1)
                    trial[4]=torch.where(trim_instead[:,None,None],best[4],trial[4])
                    trimmed=(best[6]+(opening_steps[:,2]*PROGRESS_STEP)[:,None,None]).clamp(0,1)
                    trial[6]=torch.where(trim_instead[:,None,None],trimmed,best[6])
                else:
                    raw=aperture_path(best[2],torch.zeros_like(best[4]),best[5],best[6])
                    delay_open,advance_close=opening_timing_steps(
                        raw,best[4],control_times,PROGRESS_STEP)
                    edge=0 if mode==1 else 1
                    factor=brackets[timing_failures[:,edge].clamp_max(len(brackets)-1)]
                    timing_step=(delay_open if mode==1 else advance_close)*factor[:,None]
                    trial[4]=(best[4]+timing_step[...,None]).clamp(-1,1)
                loss,cost,obstacle,barrier,_,primary,opening=objective(*trial)
                if not torch.isfinite(loss).all():
                    raise RuntimeError('Nonfinite opening refinement loss')
                guide.published_values=None;guide.published_body_gaps=None
                value=loss/SOFT_OBJECTIVE_SCALE
                preferred=(obstacle<best_avoidance)|((obstacle==best_avoidance)&(value<=bestcost))
                eligible=(selected>=0)&preferred&subordinate_improvement(
                    primary,opening,best_primary,best_opening)
                if opening_tick%8==1:
                    # Backtrack a coupled window with a single blocking term.
                    # If it has multiple conflicts, spend that retry on peak
                    # width instead; independent edge trials stay reserved.
                    tolerance=8*torch.finfo(primary.dtype).eps*best_primary.abs()
                    retry_window=(~eligible)&((primary>best_primary+tolerance).sum(-1)<=1)
                feasible=torch.zeros_like(eligible)
                pending=torch.where(eligible)[0]
                if len(pending):
                    published=materialize(trial)
                    feasible[pending]=guide.certify(*(part[pending] for part in published),owners=pending)
                improved=eligible&feasible
                candidates.append((value.clone(),feasible.clone(),*trial,
                    obstacle.clone(),barrier.clone()))
                selected=torch.where(improved,torch.full_like(selected,len(candidates)-1),selected)
                best=tuple(torch.where(improved[:,None,None],new,old) for new,old in zip(trial,best))
                bestcost=torch.where(improved,value,bestcost)
                best_avoidance=torch.where(improved,obstacle,best_avoidance)
                best_primary=torch.where(improved[:,None],primary,best_primary)
                best_opening=torch.where(improved[:,None],opening,best_opening)
                primary_history.append(primary.clone());opening_history.append(opening.clone())
                refinement_channel=torch.full_like(channel,16+mode)
                refinement_channel=torch.where(trim_instead,18,refinement_channel)
                evaluated_channels.append(refinement_channel)
                incumbent_updates.append(improved.clone());refinement_updates.append(improved.clone())
                exploration_updates.append(torch.zeros_like(improved))
                active_mode=torch.where(trim_instead,2,torch.full_like(channel,mode))
                previous=opening_steps[owner,active_mode]
                opening_steps[owner,active_mode]=torch.where(improved,(previous*1.5).clamp_max(1),previous*.5)
                if mode in (1,3):
                    # Clipping and control-rate sampling make timing polls
                    # nonmonotone. Cover both sides of a rejected step; do not
                    # spend all remaining trials in an unchanged flat region.
                    timing_failures[:,edge]=torch.where(improved,0,timing_failures[:,edge]+1)
                aperture_count+=1

    guide.main_objective_evaluations=main_evaluations
    guide.aperture_objective_evaluations=aperture_count
    good=selected>=0
    best=tuple(torch.where(good[:,None,None],value,other)
               for value,other in zip(best,diagnostic_best))
    values=torch.stack([candidate[0] for candidate in candidates])
    take=torch.where(good,selected,diagnostic_selected)
    obstacles=torch.stack([candidate[-2] for candidate in candidates])
    barriers=torch.stack([candidate[-1] for candidate in candidates])
    best_obstacle=obstacles[take,owner];best_barrier=barriers[take,owner]
    best_feasible=good
    result=materialize(best)
    guide.selected_objective_evaluation=selected
    for field in ('mesh_valid','inverse_checked','inverse_valid'):
        if hasattr(guide,field):getattr(guide,field).copy_(good)
    densea=curve(*best)[2].detach()
    chosen_cost=torch.stack(guide.future_clearance_history)[take,owner]
    diagnostics=dict(initial_cost=initial,final_cost=bestcost,
        initial_obstacle_cost=initial_obstacle,final_obstacle_cost=best_obstacle,
        initial_future_handle_clearance_cost=initial_barrier,final_future_handle_clearance_cost=best_barrier,
        initial_aperture_gradient_norm=initial_aperture_gradient,
        max_aperture_control_change_rad=best[2].abs().amax((-1,-2)),
        max_aperture_path_change_rad=(densea-angles).abs().amax(-1),
        max_pose_progress_change=best[3].abs().amax((-1,-2)),
        max_aperture_progress_change=best[4].abs().amax((-1,-2)),
        sampled_route_feasible=best_feasible,selected_objective_evaluation=selected,
        full_certificate_attempts=guide.certificate_attempts,
        evaluated_channels=torch.stack(evaluated_channels).transpose(0,1),
        evaluated_certificates=torch.stack([candidate[1] for candidate in candidates]).transpose(0,1),
        incumbent_updates=torch.stack(incumbent_updates).transpose(0,1),
        exploration_updates=torch.stack(exploration_updates).transpose(0,1),
        evaluated_costs=values.transpose(0,1),future_handle_clearance_cost=chosen_cost)
    diagnostics.update(evaluated_primary_terms=torch.stack(primary_history).transpose(0,1),
        evaluated_opening_measures=torch.stack(opening_history).transpose(0,1),
        subordinate_updates=torch.stack(refinement_updates).transpose(0,1),
        final_primary_terms=best_primary,final_opening_measures=best_opening,
        main_search_primary_terms=main_primary,main_search_opening_measures=main_opening,
        main_search_cost=main_cost,main_search_selected_evaluation=main_selected,
        aperture_contraction=best[5].flatten(1),aperture_peak_trim=best[6].flatten(1))
    diagnostics['release_progress_offset']=best[7].flatten(1)
    # Keep diagnostics on the device. Offline/reporting clients serialize them
    # only after planning has completed.
    metrics={key:value.detach() for key,value in diagnostics.items()}
    metrics.update(optimizer='joint_search_with_subordinate_opening_refinement',
        primary_term_names=['union_avoidance','future_handle','ik','smooth_execution_seconds',
            'position_smoothness','position_offset_squared','rotation_offset_squared','aperture_offset_squared'],
        opening_measure_names=['peak_rad','opening_exposure_rad_s','open_seconds'],
        iterations=tick,objective_evaluations=main_evaluations+aperture_count,
        main_objective_evaluations=main_evaluations,main_evaluation_limit=MAX_EVALUATIONS,
        aperture_objective_evaluations=aperture_count,aperture_evaluation_limit=aperture_evaluations,
        knots=control_knots,optimization_variables=dimension+1,red_points=int(soft_region.cover.points.shape[-2]),
        distance_queries='red cuboid triangle SAT',red_cell_m=soft_region.cover.stats['cell_m'])
    scene._ee_gradient_last_metrics=metrics
    guide.published_values=None
    guide.published_body_gaps=None
    return result
