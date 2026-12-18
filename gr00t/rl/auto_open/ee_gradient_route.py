"""Small-knot EE trajectory updates with asset-derived full red-region covers.

Only proposals change. Existing original-mesh, contact, IK and follow-up
certificates remain authoritative. No wall-clock cutoffs or execution changes.
"""
import math
import torch
from .gripper_soft_region import GripperSoftRegion, RED_REGION_COST_WEIGHT, trajectory_red_cost
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.motion_math import _quat_multiply,_quat_conjugate

MAX_EVALUATIONS=20
ITERATIONS=MAX_EVALUATIONS-1
KNOTS=9
QUERIES=65

def nlerp(a,b,u):
    b=torch.where((a*b).sum(-1,keepdim=True)<0,-b,b)
    v=torch.lerp(a,b,u[...,None])
    return v/v.norm(dim=-1,keepdim=True).clamp_min(1e-12)

def optimize_route(p,q,a,length,rows,model,scene,opened,closed,*,dt,capacity,panel_index,lever=None,iterations=ITERATIONS,roots=None,joints=None,joint_limits=None,comfort=None,fixed_prefix_fraction=0.,grow_output=False,release_guide=None):
    """Optimize a batch of trajectories; scene owners may repeat for candidates.

    Knots, curvature, line search and best iterates remain independent per row.
    Release guidance adds duration and final certification of evaluated iterates.
    """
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
    terminal_penetration=None
    if lever is not None:
        # Read the fixed boundary once; its contact is never an admission gate.
        fg,mg,*_=lever.gaps(rows,model,end,end_q,a[owner,length-1],maximum_distance=.010)
        terminal_penetration=(-torch.stack((fg,mg),-1)).clamp_min(0)
    soft_region=GripperSoftRegion(model,scene,rows,panel_index,lever=lever,integrate=release_guide is None)
    def original(width):
        t=torch.linspace(0,1,width,device=device)[None]*(length[:,None]-1)
        j=t.long();nextj=torch.minimum(j+1,length[:,None]-1);u=t-j
        batch=torch.arange(n,device=device)[:,None]
        bp=torch.lerp(p[batch,j],p[batch,nextj],u[...,None].double())
        bq=nlerp(q[batch,j],q[batch,nextj],u.double())
        ba=torch.lerp(a[batch,j],a[batch,nextj],u.double())
        return (bp-anchor[:,None]).float(),bq.float(),ba.float()
    queryp,queryq,angles=original(QUERIES)
    if comfort is None and lever is not None:
        from .ee_aperture import aperture_comfort
        angles,comfort=aperture_comfort(queryp.double()+anchor[:,None],queryq.double(),
            angles.double(),rows,model,lever,opened,closed,grasp=True)
        angles=angles.float()
    aperture_delta=torch.nn.Parameter(torch.zeros(n,KNOTS-2,1,device=device))
    queryt=torch.linspace(0,KNOTS-1,QUERIES,device=device);ix=queryt.long().clamp_max(KNOTS-2);u=queryt-ix
    delta=torch.nn.Parameter(torch.zeros(n,KNOTS-2,3,device=device));rotation=torch.nn.Parameter(torch.zeros(n,KNOTS-2,3,device=device))
    candidates=[]
    position_step=.03 if release_guide is not None else .015
    rotation_step=.20 if release_guide is not None else .05
    best=None;bestcost=p.new_full((n,),float('inf')).float();initial=None
    initial_aperture_gradient=None
    initial_red=None;initial_barrier=None;best_red=None;best_barrier=None;best_feasible=None
    def paths():
        zero=delta.new_zeros(n,1,3)
        move=torch.cat((zero,delta,zero),1);rv=torch.cat((zero,rotation,zero),1)
        if fixed_prefix_fraction:
            freeze=int(math.ceil(fixed_prefix_fraction*(KNOTS-1)))
            mask=(torch.arange(KNOTS,device=device)>freeze)[None,:,None]
            mask=mask | (torch.arange(KNOTS,device=device)==KNOTS-1)[None,:,None]
            move=move*mask;rv=rv*mask
        if release_guide is None:
            dq=torch.cat((torch.ones(n,KNOTS,1,device=device),rv*.5),-1)
        else:
            theta=rv.norm(dim=-1,keepdim=True)
            dq=torch.cat(((theta*.5).cos(),rv*.5*torch.sinc(theta/(2*math.pi))),-1)
        da=torch.cat((zero[:,:,:1],aperture_delta,zero[:,:,:1]),1)
        return move,dq/dq.norm(dim=-1,keepdim=True),da
    def aperture_path(da):
        from .ee_aperture import single_open_close
        raw=angles+torch.lerp(da[:,ix,0],da[:,ix+1,0],u[None])
        return single_open_close(raw,a[:,0].float(),closed.float(),opened.float(),
                                 preserve_future=release_guide is None)
    def objective(knots,quats,da):
        live_angles=aperture_path(da)
        pp=queryp+torch.lerp(knots[:,ix],knots[:,ix+1],u[None,:,None])
        qq=_quat_multiply(nlerp(quats[:,ix],quats[:,ix+1],u[None]),queryq)
        # Forward angular difference: all 65 aperture derivatives in one
        # additional original-geometry query, not one query per variable.
        world=pp.double()+anchor[:,None]
        exact=soft_region.penalty(world,qq,live_angles.detach())
        step=soft_region.cover.angle_step
        probe=(live_angles.detach()+step).clamp_max(0)
        probe=torch.where((probe-live_angles.detach()).abs()>1e-8,probe,
                          torch.maximum(live_angles.detach()-step,opened[:,None].float()))
        difference=probe-live_angles.detach()
        with torch.no_grad():
            shifted=soft_region.penalty(world.detach(),qq.detach(),probe)
            angular_gradient=(shifted-exact.detach())/torch.where(difference<0,difference.clamp_max(-1e-12),difference.clamp_min(1e-12))
        live_red=exact+(live_angles-live_angles.detach())*angular_gradient
        red=(trajectory_red_cost(live_red) if release_guide is None else live_red.mean(-1)).float()
        barrier=torch.zeros_like(red);feasible=torch.ones(n,device=device,dtype=torch.bool)
        if lever is not None:
            # Contact guidance uses exactly the references that would be
            # published, including aperture interpolation and retiming.
            # A fixed 65-pose screen can miss a narrow contact transition.
            with torch.no_grad():
                wp0,wq0=world_knots(pp.detach(),qq.detach())
                rp,rq,ra,rl=retime_grasp_knots(wp0,wq0,
                    a[:,0],opened,closed,dt=dt,capacity=capacity,aperture_knots=live_angles.detach().double())
                active=torch.arange(capacity,device=device)[None]<(rl[:,None]-1).clamp_max(capacity)
                owner,sample=torch.where(active)
                actualp=rp[owner,sample];actualq=rq[owner,sample]
                # Recover a local interpolation carrier without differentiating
                # through ceil/acos in the unchanged publication schedule.
                reference=qq[:,:1].detach()
                sourceq=qq.detach()*torch.where((qq.detach()*reference).sum(-1,keepdim=True)<0,-1.,1.)
                targetq=actualq*torch.where((actualq*reference[owner,0]).sum(-1,keepdim=True)<0,-1.,1.)
                features=torch.cat((pp.detach().double(),sourceq.double()*.05,live_angles.detach().double()[...,None]*.02),-1)
                target=torch.cat((actualp-anchor[owner],targetq*.05,ra[owner,sample,None]*.02),-1)
                left=features[owner,:-1];edge=features[owner,1:]-left
                fraction=(((target[:,None]-left)*edge).sum(-1)/edge.square().sum(-1).clamp_min(1e-20)).clamp(0,1)
                error=(target[:,None]-left-fraction[...,None]*edge).square().sum(-1)
                segment=error.argmin(-1);index=torch.arange(len(owner),device=device)
                fraction=fraction[index,segment]
            carrierp=torch.lerp(pp[owner,segment],pp[owner,segment+1],fraction[:,None].float()).double()+anchor[owner]
            carrierq=nlerp(qq[owner,segment],qq[owner,segment+1],fraction.float()).double()
            carriera=torch.lerp(live_angles[owner,segment],live_angles[owner,segment+1],fraction.float())
            wp0=actualp+(carrierp-carrierp.detach())
            wq0=actualq+(carrierq-carrierq.detach())
            with torch.no_grad():
                fg,mg,fn,mn,contacts=lever.gaps(rows[owner],model,wp0.detach(),wq0.detach(),ra[owner,sample],maximum_distance=.010,return_points=True)
                normals=torch.stack((fn,mn),1)
                gaps=torch.stack((fg,mg),-1)
                from .grasp_geometry import HANDLE_CONTACT_TOLERANCE_M
                from gr00t.rl.robot_control.path_acceptance import terminal_weight
                arrival=terminal_weight(rp,rq,rl.clamp_max(capacity),.05)[owner,sample]
                inherited=terminal_penetration[owner]*arrival[:,None]
                limit=torch.maximum(torch.full_like(gaps,HANDLE_CONTACT_TOLERANCE_M-.0001),inherited)
                bad=(gaps<-limit).any(-1)
                failures=torch.zeros(n,device=device,dtype=torch.long).index_add_(0,owner,bad.long())
                feasible=(failures==0)&(rl<=capacity)
                witness=wp0.detach()[:,None]+rotate(wq0.detach()[:,None],contacts)
            local_witness=rotate(_quat_conjugate(wq0)[:,None],witness-wp0[:,None])
            linearized=gaps+((local_witness-contacts)*normals).sum(-1)
            axis=rotate(model.moving_pose(ra[owner,sample]),model.axis.expand(len(owner),-1))
            jaw_velocity=torch.cross(axis,contacts[:,1]-model.pivot,dim=-1)
            angular_gap=-(jaw_velocity*normals[:,1]).sum(-1)
            angular_carrier=(carriera-carriera.detach()).double()
            linearized=linearized+torch.stack((torch.zeros_like(angular_carrier),angular_carrier*angular_gap),-1)
            target=torch.minimum(torch.full_like(linearized,.00005),-inherited)
            penalty=(target-linearized).clamp_min(0).square().amax(-1).float()
            barrier=torch.zeros_like(red).index_add_(0,owner,penalty)/active.sum(-1).clamp_min(1)
        ik_cost=torch.zeros_like(red)
        if roots is not None:
            from gr00t.rl.robot_control.pose_planning import solve_pose_grid,PLANNING_POSITION_TOLERANCE_M
            from gr00t.rl.robot_control.path_acceptance import prefix_weight,terminal_weight
            worldp,worldq=world_knots(pp,qq)
            with torch.no_grad():
                inverse=solve_pose_grid(worldp.detach(),worldq.detach(),roots,joints,joint_limits)
                weight=prefix_weight(worldp.detach(),worldq.detach(),.05)
                initial_p=inverse.position_error[:,0].norm(dim=-1)
                initial_q=inverse.orientation_error[:,0].norm(dim=-1)
                ptol=torch.maximum(torch.full_like(weight,PLANNING_POSITION_TOLERANCE_M),initial_p[:,None]*weight)
                qtol=1e-4+initial_q[:,None]*weight
                arrival=terminal_weight(worldp,worldq,torch.full((n,),QUERIES,device=device,dtype=torch.long),.05)
                pe=inverse.position_error.norm(dim=-1);qe=inverse.orientation_error.norm(dim=-1)
                ptol=torch.maximum(ptol,pe[:,-1:]*arrival)
                qtol=qtol+qe[:,-1:]*arrival
                margin=torch.minimum(inverse.arm_joint_positions-joint_limits[...,0],joint_limits[...,1]-inverse.arm_joint_positions).amin(-1)
                feasible &= ((pe<=ptol)&(qe<=qtol)&(margin>=0)&torch.isfinite(pe)&torch.isfinite(qe))[:,:-1].all(-1)
                achieved_p=inverse.command_position_world
                achieved_q=inverse.command_orientation_world_wxyz
                target_p=torch.maximum(torch.maximum(torch.full_like(weight,.001),initial_p[:,None]*weight),pe[:,-1:]*arrival)
            position_residual=(worldp-achieved_p).norm(dim=-1)
            relative=_quat_multiply(worldq,_quat_conjugate(achieved_q))
            orientation_residual=relative[...,1:].norm(dim=-1)
            ik_cost=((position_residual-target_p).clamp_min(0).square()+
                     .01*(orientation_residual-qtol).clamp_min(0).square())[:,:-1].mean(-1).float()
        comfort_cost=torch.zeros_like(red)
        if comfort is not None:
            outside=(comfort['low']-live_angles).clamp_min(0)+(live_angles-comfort['high']).clamp_min(0)
            comfort_cost=(outside*comfort['slope']).square().mean(-1)
        if release_guide is not None:
            release_p,release_q=world_knots(pp,qq)
            release_barrier,live_comfort,certified=release_guide(release_p,release_q,live_angles)
            barrier=barrier+release_barrier
            comfort_cost=live_comfort
            feasible &= certified
        cost=red+barrier*50+ik_cost*20+comfort_cost
        velocity=(knots if release_guide is None else pp)
        velocity=velocity[:,1:]-velocity[:,:-1]
        smooth=(velocity[:,1:]-velocity[:,:-1]).square().sum((-1,-2))
        position_weight=.08 if release_guide is None else .001
        rotation_weight=.0003 if release_guide is None else .00003
        loss=cost*RED_REGION_COST_WEIGHT+smooth*.15+delta.square().sum((-1,-2))*position_weight+rotation.square().sum((-1,-2))*rotation_weight+aperture_delta.square().sum((-1,-2))*.00003
        if release_guide is not None:
            from .ee_release_guidance import smooth_execution_seconds
            loss=loss+.03*smooth_execution_seconds(pp,qq,live_angles,dt)
        return loss,cost,red,barrier,feasible
    dimension=7*(KNOTS-2)
    scale=p.new_tensor([1.]*(3*(KNOTS-2))+[10.]*(4*(KNOTS-2))).float()
    identity=torch.eye(dimension,device=device)[None].expand(n,-1,-1)
    inverse=identity*scale[None,:,None]
    base=None;base_loss=None;base_gradient=None;direction=None;base_feasible=None
    alpha=torch.ones(n,device=device)
    with torch.enable_grad():
        for tick in range(iterations+1):
            delta.grad=None;rotation.grad=None;aperture_delta.grad=None
            knots,quats,da=paths();loss,cost,red,barrier,feasible=objective(knots,quats,da)
            if not torch.isfinite(loss).all():raise RuntimeError('Nonfinite EE optimization loss')
            loss.sum().backward()
            gradient=torch.cat((delta.grad.flatten(1),rotation.grad.flatten(1),aperture_delta.grad.flatten(1)),1)
            if not torch.isfinite(gradient).all():raise RuntimeError('Nonfinite EE optimization gradient')
            if initial_aperture_gradient is None:initial_aperture_gradient=aperture_delta.grad.detach().norm(dim=(-1,-2))
            current=torch.cat((delta.detach().flatten(1),rotation.detach().flatten(1),aperture_delta.detach().flatten(1)),1)
            # Rank with the same regularized objective used by the step rule.
            value=loss.detach()/1500
            if release_guide is not None:
                candidates.append((value.clone(),feasible.clone(),knots.detach().clone(),quats.detach().clone(),da.detach().clone(),red.detach().clone(),barrier.detach().clone()))
            if best_feasible is None:improved=value<bestcost
            else:improved=(feasible&(~best_feasible|(value<bestcost)))|(~feasible&~best_feasible&(value<bestcost))
            if initial is None:
                initial=value.clone();initial_red=red.detach().clone();initial_barrier=barrier.detach().clone();best_feasible=feasible.clone()
                best=(knots.detach().clone(),quats.detach().clone(),da.detach().clone());best_red=red.detach().clone();best_barrier=barrier.detach().clone()
            else:
                best=tuple(torch.where(improved[:,None,None],new.detach(),old) for new,old in zip((knots,quats,da),best))
                best_red=torch.where(improved,red.detach(),best_red);best_barrier=torch.where(improved,barrier.detach(),best_barrier)
            bestcost=torch.where(improved,value,bestcost);best_feasible=torch.where(improved,feasible,best_feasible)
            if tick==iterations:break
            with torch.no_grad():
                if base is None:
                    accepted=torch.ones(n,device=device,dtype=torch.bool)
                    base=current.clone();base_loss=loss.detach().clone();base_gradient=gradient.detach().clone();base_feasible=feasible.clone()
                else:
                    step=current-base
                    accepted=loss.detach()<=base_loss+1.e-4*(base_gradient*step).sum(-1)
                    if release_guide is not None:
                        accepted &= ~base_feasible | feasible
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
                    base_feasible=torch.where(accepted,feasible,base_feasible)
                    base_gradient=torch.where(accepted[:,None],gradient.detach(),base_gradient)
                proposed=-torch.bmm(inverse,base_gradient[:,:,None])[:,:,0]
                # One common trust scaling preserves a descent direction even
                # when inverse curvature couples different control points.
                position=proposed[:,:3*(KNOTS-2)].reshape(n,KNOTS-2,3)
                orientation=proposed[:,3*(KNOTS-2):6*(KNOTS-2)].reshape(n,KNOTS-2,3)
                aperture_step=proposed[:,6*(KNOTS-2):]
                ratio=torch.maximum(position.norm(dim=-1).amax(-1)/position_step,
                    torch.maximum(orientation.norm(dim=-1).amax(-1)/rotation_step,aperture_step.abs().amax(-1)/.08)).clamp_min(1)
                proposed=proposed/ratio[:,None]
                fallback=-base_gradient*scale
                fp=fallback[:,:3*(KNOTS-2)].reshape(n,KNOTS-2,3)
                fr=fallback[:,3*(KNOTS-2):6*(KNOTS-2)].reshape(n,KNOTS-2,3)
                fa=fallback[:,6*(KNOTS-2):]
                factor=torch.maximum(fp.norm(dim=-1).amax(-1)/position_step,
                    torch.maximum(fr.norm(dim=-1).amax(-1)/rotation_step,fa.abs().amax(-1)/.08)).clamp_min(1)
                fallback=fallback/factor[:,None]
                descending=(proposed*base_gradient).sum(-1)<0
                proposed=torch.where(descending[:,None],proposed,fallback)
                if direction is None:direction=proposed
                else:direction=torch.where(accepted[:,None],proposed,direction)
                alpha=torch.where(accepted,torch.ones_like(alpha),alpha*.5)
                trial=base+alpha[:,None]*direction
                dp=trial[:,:3*(KNOTS-2)].reshape_as(delta)
                dr=trial[:,3*(KNOTS-2):6*(KNOTS-2)].reshape_as(rotation)
                ad=trial[:,6*(KNOTS-2):].reshape_as(aperture_delta)
                # Local line-search trust steps bound each move. Do not impose the
                # previous 8cm box around an unnecessarily high seed corridor.
                if release_guide is None:
                    dp*=.08/dp.norm(dim=-1,keepdim=True).clamp_min(.08)
                    dr=dr.clamp(-.35,.35)
                else:
                    dr=dr*(math.pi/dr.norm(dim=-1,keepdim=True).clamp_min(math.pi))
                delta.copy_(dp);rotation.copy_(dr);aperture_delta.copy_(ad.clamp(-1.0472,1.0472))
    def materialize(controls):
        knots,quats,da=controls
        densea=aperture_path(da).detach()
        pp=queryp+torch.lerp(knots[:,ix],knots[:,ix+1],u[None,:,None])
        qq=_quat_multiply(nlerp(quats[:,ix],quats[:,ix+1],u[None]),queryq)
        pp,qq=world_knots(pp,qq)
        return retime_grasp_knots(pp,qq,a[:,0],opened,closed,dt=dt,
            capacity=None if grow_output else capacity,aperture_knots=densea.double())
    if release_guide is None:
        result=materialize(best)
    else:
        # Each environment ranks only its own evaluated iterates. Certification
        # visits unresolved rows, retaining their original scene owner indices.
        values=torch.stack([candidate[0] for candidate in candidates])
        screens=torch.stack([candidate[1] for candidate in candidates])
        rank=values.argsort(dim=0,stable=True)
        order=(~screens.gather(0,rank)).to(torch.int64).argsort(dim=0,stable=True)
        rank=rank.gather(0,order)
        selected=torch.full((n,),-1,device=device,dtype=torch.long)
        retained=[torch.stack([candidate[i] for candidate in candidates]) for i in range(2,5)]
        for depth in range(len(candidates)):
            pending=torch.where((selected<0)&release_guide.eligible)[0]
            if not len(pending):break
            indices=rank[depth]
            controls=tuple(value[indices,owner] for value in retained)
            trial=materialize(controls)
            accepted=release_guide.certify(*(value[pending] for value in trial),owners=pending)
            good=pending[accepted]
            selected[good]=indices[good]
        take=selected.clamp_min(0)
        good=selected>=0
        best=tuple(torch.where(good[:,None,None],value[take,owner],old)
                   for value,old in zip(retained,best))
        bestcost=torch.where(good,values[take,owner],bestcost)
        reds=torch.stack([candidate[5] for candidate in candidates])
        barriers=torch.stack([candidate[6] for candidate in candidates])
        best_red=torch.where(good,reds[take,owner],best_red)
        best_barrier=torch.where(good,barriers[take,owner],best_barrier)
        best_feasible=good
        result=materialize(best)
        release_guide.selected_objective_evaluation=selected
    knots,quats,da=best
    densea=aperture_path(da).detach()
    metrics=[]
    for i in range(n):
        metrics.append(dict(initial_cost=float(initial[i]),final_cost=float(bestcost[i]),initial_red_cost=float(initial_red[i]),final_red_cost=float(best_red[i]),initial_contact_barrier=float(initial_barrier[i]),final_contact_barrier=float(best_barrier[i]),red_points=int(soft_region.cover.points.shape[-2]),distance_queries='red cuboid triangle SAT',red_cell_m=soft_region.cover.stats['cell_m'],iterations=iterations,objective_evaluations=iterations+1,knots=KNOTS,optimizer="joint_pose_aperture_comfort_band",optimization_variables=dimension,comfort_cost_m2=float((((comfort["low"][i]-densea[i]).clamp_min(0)+(densea[i]-comfort["high"][i]).clamp_min(0))*comfort["slope"]).square().mean()) if comfort is not None else 0.,initial_aperture_gradient_norm=float(initial_aperture_gradient[i]),max_aperture_control_change_rad=float(da[i].abs().max()),max_aperture_path_change_rad=float((densea[i]-angles[i]).abs().max()),sampled_route_feasible=bool(best_feasible[i])))
    if release_guide is not None:
        for i,metric in enumerate(metrics):
            metric['optimizer']='single_curve_release_pose_aperture_duration'
            chosen=int(selected[i])
            metric['selected_objective_evaluation']=chosen if chosen>=0 else None
            metric['full_certificate_attempts']=int(release_guide.certificate_attempts[i])
            metric['comfort_cost_m2']=float(release_guide.comfort_history[chosen][i]) if chosen>=0 else None
    scene._ee_gradient_last_metrics=metrics
    return result
