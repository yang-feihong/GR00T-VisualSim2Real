"""Small-knot EE trajectory updates with asset-derived full red-region covers.

Only proposals change. Existing original-mesh, contact, IK and follow-up
certificates remain authoritative. No wall-clock cutoffs or execution changes.
"""
from copy import copy
import torch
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

def soft_scene(scene,panel_index,lever=None):
    result=copy(scene)
    result.mesh_groups=[(i,g) for i,g in scene.mesh_groups if i!=panel_index]
    result.box_groups=[g for g in scene.box_groups if g[0]!=panel_index]
    if lever is not None:
        from types import SimpleNamespace
        from gr00t.rl.robot_control.triangle_collision import TriangleCollision
        geometries=getattr(lever,'_ee_soft_target_geometries',None)
        if geometries is None:
            geometries=[TriangleCollision(mesh.points,mesh.device,indices=mesh.faces) for mesh in lever.root_target_meshes]
            lever._ee_soft_target_geometries=geometries
        group=SimpleNamespace(geometries=geometries,scene_indices=lever.root_target_indices,origins=lever.pose[:,:3],orientations=lever.pose[:,3:7])
        result.mesh_groups=result.mesh_groups+[(-2,group)]
    result._outer_scene_mesh_bank=None
    return result


def optimize_route(p,q,a,length,rows,model,scene,opened,closed,*,dt,capacity,panel_index,lever=None,iterations=ITERATIONS,roots=None,joints=None,joint_limits=None):
    """Optimize a batch of trajectories; scene owners may repeat for candidates.

    Knots, curvature, line search and best iterates remain independent per row.
    """
    if not 0 <= iterations < MAX_EVALUATIONS:
        raise ValueError("EE optimization allows at most 20 objective evaluations")
    from .grasp_routes import retime_grasp_knots
    from .ee_red_box_cover import build_box_cover
    from .ee_red_boxes_gpu import PackedRedBoxScene
    cover=build_box_cover(model)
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
    query_scene=PackedRedBoxScene(soft_scene(scene,panel_index,lever),rows)
    def original(width):
        t=torch.linspace(0,1,width,device=device)[None]*(length[:,None]-1)
        j=t.long();nextj=torch.minimum(j+1,length[:,None]-1);u=t-j
        batch=torch.arange(n,device=device)[:,None]
        bp=torch.lerp(p[batch,j],p[batch,nextj],u[...,None].double())
        bq=nlerp(q[batch,j],q[batch,nextj],u.double())
        ba=torch.lerp(a[batch,j],a[batch,nextj],u.double())
        return (bp-anchor[:,None]).float(),bq.float(),ba.float()
    queryp,queryq,angles=original(QUERIES);densep,denseq,densea=original(65)
    queryt=torch.linspace(0,KNOTS-1,QUERIES,device=device);ix=queryt.long().clamp_max(KNOTS-2);u=queryt-ix
    local,weights,halves=cover.select_boxes(angles)
    anyactive=(weights>0).reshape(-1,weights.shape[-1]).any(0)
    local=local[...,anyactive,:].float();weights=weights[...,anyactive].float()
    halves=halves[...,anyactive,:]
    delta=torch.nn.Parameter(torch.zeros(n,KNOTS-2,3,device=device));rotation=torch.nn.Parameter(torch.zeros(n,KNOTS-2,3,device=device))
    best=None;bestcost=p.new_full((n,),float('inf')).float();initial=None
    initial_red=None;initial_barrier=None;best_red=None;best_barrier=None;best_feasible=None
    def paths():
        zero=delta.new_zeros(n,1,3)
        move=torch.cat((zero,delta,zero),1);rv=torch.cat((zero,rotation,zero),1)
        dq=torch.cat((torch.ones(n,KNOTS,1,device=device),rv*.5),-1)
        return move,dq/dq.norm(dim=-1,keepdim=True)
    def objective(knots,quats):
        pp=queryp+torch.lerp(knots[:,ix],knots[:,ix+1],u[None,:,None])
        qq=_quat_multiply(nlerp(quats[:,ix],quats[:,ix+1],u[None]),queryq)
        with torch.no_grad():
            gap,normal,witness=query_scene.overlap(pp.detach().double()+anchor[:,None],qq.detach(),local,halves,cover.local_axes)
        live=pp[:,:,None]+rotate(qq[:,:,None],witness)
        gap=gap+((live-live.detach())*normal).sum(-1)
        deficit=(.001-gap).clamp_min(0)

        red=(deficit.square()*weights).amax(-1).mean(-1)
        barrier=torch.zeros_like(red);feasible=torch.ones(n,device=device,dtype=torch.bool)
        if lever is not None:
            # Contact guidance uses exactly the references that would be
            # published, including aperture interpolation and retiming.
            # A fixed 65-pose screen can miss a narrow contact transition.
            with torch.no_grad():
                wp0,wq0=world_knots(pp.detach(),qq.detach())
                rp,rq,ra,rl=retime_grasp_knots(wp0,wq0,
                    a[:,0],opened,closed,dt=dt,capacity=capacity,aperture_knots=angles.double())
                active=torch.arange(capacity,device=device)[None]<(rl[:,None]-1).clamp_max(capacity)
                owner,sample=torch.where(active)
                actualp=rp[owner,sample];actualq=rq[owner,sample]
                # Recover a local interpolation carrier without differentiating
                # through ceil/acos in the unchanged publication schedule.
                reference=qq[:,:1].detach()
                sourceq=qq.detach()*torch.where((qq.detach()*reference).sum(-1,keepdim=True)<0,-1.,1.)
                targetq=actualq*torch.where((actualq*reference[owner,0]).sum(-1,keepdim=True)<0,-1.,1.)
                features=torch.cat((pp.detach().double(),sourceq.double()*.05,angles.double()[...,None]*.02),-1)
                target=torch.cat((actualp-anchor[owner],targetq*.05,ra[owner,sample,None]*.02),-1)
                left=features[owner,:-1];edge=features[owner,1:]-left
                fraction=(((target[:,None]-left)*edge).sum(-1)/edge.square().sum(-1).clamp_min(1e-20)).clamp(0,1)
                error=(target[:,None]-left-fraction[...,None]*edge).square().sum(-1)
                segment=error.argmin(-1);index=torch.arange(len(owner),device=device)
                fraction=fraction[index,segment]
            carrierp=torch.lerp(pp[owner,segment],pp[owner,segment+1],fraction[:,None].float()).double()+anchor[owner]
            carrierq=nlerp(qq[owner,segment],qq[owner,segment+1],fraction.float()).double()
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
        cost=red+barrier*50+ik_cost*20
        velocity=knots[:,1:]-knots[:,:-1]
        smooth=(velocity[:,1:]-velocity[:,:-1]).square().sum((-1,-2))
        loss=cost*1500+smooth*.15+delta.square().sum((-1,-2))*.08+rotation.square().sum((-1,-2))*.0003
        return loss,cost,red,barrier,feasible
    dimension=6*(KNOTS-2)
    scale=p.new_tensor([1.]*(3*(KNOTS-2))+[10.]*(3*(KNOTS-2))).float()
    identity=torch.eye(dimension,device=device)[None].expand(n,-1,-1)
    inverse=identity*scale[None,:,None]
    base=None;base_loss=None;base_gradient=None;direction=None
    alpha=torch.ones(n,device=device)
    with torch.enable_grad():
        for tick in range(iterations+1):
            delta.grad=None;rotation.grad=None
            knots,quats=paths();loss,cost,red,barrier,feasible=objective(knots,quats)
            if not torch.isfinite(loss).all():raise RuntimeError('Nonfinite EE optimization loss')
            loss.sum().backward()
            gradient=torch.cat((delta.grad.flatten(1),rotation.grad.flatten(1)),1)
            if not torch.isfinite(gradient).all():raise RuntimeError('Nonfinite EE optimization gradient')
            current=torch.cat((delta.detach().flatten(1),rotation.detach().flatten(1)),1)
            # Rank with the same regularized objective used by the step rule.
            value=loss.detach()/1500
            if best_feasible is None:improved=value<bestcost
            else:improved=(feasible&(~best_feasible|(value<bestcost)))|(~feasible&~best_feasible&(value<bestcost))
            if initial is None:
                initial=value.clone();initial_red=red.detach().clone();initial_barrier=barrier.detach().clone();best_feasible=feasible.clone()
                best=(knots.detach().clone(),quats.detach().clone());best_red=red.detach().clone();best_barrier=barrier.detach().clone()
            else:
                best=tuple(torch.where(improved[:,None,None],new.detach(),old) for new,old in zip((knots,quats),best))
                best_red=torch.where(improved,red.detach(),best_red);best_barrier=torch.where(improved,barrier.detach(),best_barrier)
            bestcost=torch.where(improved,value,bestcost);best_feasible=torch.where(improved,feasible,best_feasible)
            if tick==iterations:break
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
                position=proposed[:,:3*(KNOTS-2)].reshape(n,KNOTS-2,3)
                orientation=proposed[:,3*(KNOTS-2):].reshape(n,KNOTS-2,3)
                ratio=torch.maximum(position.norm(dim=-1).amax(-1)/.015,
                    orientation.norm(dim=-1).amax(-1)/.05).clamp_min(1)
                proposed=proposed/ratio[:,None]
                fallback=-base_gradient*scale
                fp=fallback[:,:3*(KNOTS-2)].reshape(n,KNOTS-2,3)
                fr=fallback[:,3*(KNOTS-2):].reshape(n,KNOTS-2,3)
                factor=torch.maximum(fp.norm(dim=-1).amax(-1)/.015,
                    fr.norm(dim=-1).amax(-1)/.05).clamp_min(1)
                fallback=fallback/factor[:,None]
                descending=(proposed*base_gradient).sum(-1)<0
                proposed=torch.where(descending[:,None],proposed,fallback)
                if direction is None:direction=proposed
                else:direction=torch.where(accepted[:,None],proposed,direction)
                alpha=torch.where(accepted,torch.ones_like(alpha),alpha*.5)
                trial=base+alpha[:,None]*direction
                dp=trial[:,:3*(KNOTS-2)].reshape_as(delta)
                dr=trial[:,3*(KNOTS-2):].reshape_as(rotation)
                dp*=.08/dp.norm(dim=-1,keepdim=True).clamp_min(.08)
                delta.copy_(dp);rotation.copy_(dr.clamp(-.35,.35))
    knots,quats=best
    denseu=torch.linspace(0,KNOTS-1,65,device=device);di=denseu.long().clamp_max(KNOTS-2);du=denseu-di
    pp=densep+torch.lerp(knots[:,di],knots[:,di+1],du[None,:,None])
    qq=_quat_multiply(nlerp(quats[:,di],quats[:,di+1],du[None]),denseq)
    pp,qq=world_knots(pp,qq)
    result=retime_grasp_knots(pp,qq,a[:,0],opened,closed,dt=dt,capacity=capacity,aperture_knots=densea.double())
    metrics=[]
    for i in range(n):
        metrics.append(dict(initial_cost=float(initial[i]),final_cost=float(bestcost[i]),initial_red_cost=float(initial_red[i]),final_red_cost=float(best_red[i]),initial_contact_barrier=float(initial_barrier[i]),final_contact_barrier=float(best_barrier[i]),red_points=int(local.shape[-2]),distance_queries='red cuboid triangle SAT',red_cell_m=cover.stats['cell_m'],iterations=iterations,objective_evaluations=iterations+1,knots=KNOTS,optimizer="bounded_bfgs_armijo",sampled_route_feasible=bool(best_feasible[i])))
    scene._ee_gradient_last_metrics=metrics
    return result
