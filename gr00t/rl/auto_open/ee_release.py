"""Joint release/withdrawal proposals and phase-aware original-mesh certificates."""
import torch
from .ee_aperture import aperture_comfort
from .gripper_transit_geometry import GripperTransitGeometry
from gr00t.rl.robot_control.ee_planning import sampled_ee_contact_clear


def reserve_release_capacity(fsm,width):
    """Grow only task storage, preserving every other environment's progress."""
    path=fsm.release_restore_path
    if width<=path.capacity:
        return
    from gr00t.rl.robot_control.motion_targets import PaddedPathBank
    grown=PaddedPathBank(len(path.length),width,path.positions.device)
    grown.positions[:,:path.capacity]=path.positions
    grown.orientations[:,:path.capacity]=path.orientations
    grown.length.copy_(path.length);grown.index.copy_(path.index)
    fsm.release_restore_path=grown
    a=fsm.release_restore_aperture_path
    fsm.release_restore_aperture_path=torch.cat((a,a[:,-1:].expand(-1,width-path.capacity)),1)


def release_handoff(p, q, lengths):
    tick = torch.arange(p.shape[1], device=p.device)[None]
    turn = torch.minimum((q-q[:, :1]).norm(dim=-1),(q+q[:, :1]).norm(dim=-1))
    changed = ((p-p[:, :1]).norm(dim=-1)>1e-5) | (turn>1e-4)
    changed &= tick < lengths[:, None]
    first = torch.where(changed, tick, lengths[:, None]).amin(-1)
    return (first-1).clamp_min(0)


@torch.no_grad()
def release_path_clear(model, scene, nonhandle_scene, rows, p, q, a, lengths, dt,
                       *, allow_initial_contacts=None):
    """Keep release-hold and departure clocks separate for every expert start.

    Original selected-handle contact is inherited only in the stationary hold.
    Every real start may retain its exact initial pairs while opening,
    then must depart within
    the shared one-second clock. New pairs and recontact never inherit it.
    """
    if allow_initial_contacts is None:
        allow_initial_contacts=torch.ones_like(rows,dtype=torch.bool)
    width=p.shape[1];tick=torch.arange(width,device=p.device)[None]
    handoff=release_handoff(p,q,lengths)
    hold=tick<=handoff[:,None]
    gap=GripperTransitGeometry(nonhandle_scene,rows,model,a).clearance(p,q,.0031,hold)
    held=((gap>=.003)|~hold).all(-1)
    index=torch.minimum(tick+handoff[:,None],(lengths-1)[:,None]).long()
    def gather(v):return v.gather(1,index[...,None].expand(-1,-1,v.shape[-1]))
    aa=a.gather(1,index)
    full=GripperTransitGeometry(scene,rows,model,aa)
    clear=sampled_ee_contact_clear(full,full,gather(p),gather(q),lengths-handoff,dt)
    if allow_initial_contacts is not None and bool(allow_initial_contacts.any()):
        # Check the full nonhandle path, retaining identity through the static
        # opening phase and withdrawal. Starting the clock after opening does
        # not permit the moving jaw to create a new frame/panel collision.
        clocks=(tick-handoff[:,None]).clamp_min(0)*dt
        nonhandle=GripperTransitGeometry(nonhandle_scene,rows,model,a)
        inherited=nonhandle.departure_clear(p,q,lengths,dt,allow_initial_contacts,
            margin=.003,sample_times_s=clocks)
        held=torch.where(allow_initial_contacts,inherited,held)
        # Preserve the original full-scene terminal 6mm requirement and give
        # inherited handle/scene pairs separate departure histories.
        full=GripperTransitGeometry(scene,rows,model,aa)
        pair_clear=full.departure_clear(gather(p),gather(q),lengths-handoff,dt,
            allow_initial_contacts,margin=0.)
        clear &= torch.where(allow_initial_contacts,pair_clear,True)
    return held & clear


@torch.no_grad()
def release_aperture_seed(p,q,a,rows,model,scene,nonhandle_scene,opened,closed,comfort,original=None,
                          *, allow_initial_contacts=None):
    """One EE corridor, eleven aperture configurations per pose, batched rows.

    A two-phase dynamic program seeds one opening/closing curve. This is not a
    bank of independently optimized EE routes. Only original meshes permit cells.
    Final timed certificates remain authoritative, including inherited contact.
    """
    if allow_initial_contacts is None:
        allow_initial_contacts=torch.ones_like(rows,dtype=torch.bool)
    n,width=a.shape;device=p.device
    lo,hi=comfort['low'].double(),comfort['high'].double()
    peak=a.argmin(-1);owner=torch.arange(n,device=device)
    outer=lo[owner,peak]
    constants=torch.stack((a.amin(-1),outer,outer-.06,outer-.12),-1)
    candidates=torch.cat((torch.stack((lo,(lo+hi)*.5,hi,a,a if original is None else original,
        opened[:,None].expand_as(a),torch.zeros_like(a)),-1),
        constants[:,None].expand(-1,width,-1)),-1)
    candidates=torch.maximum(candidates.clamp_max(0),opened[:,None,None]).sort(-1,descending=True).values
    k=candidates.shape[-1]
    pp=p[:,:,None].expand(-1,-1,k,-1).reshape(n,-1,3)
    qq=q[:,:,None].expand(-1,-1,k,-1).reshape(n,-1,4)
    aa=candidates.reshape(n,-1)
    mask=torch.ones_like(aa,dtype=torch.bool)
    gap=GripperTransitGeometry(scene,rows,model,aa).clearance(pp,qq,.0031,mask).reshape(n,width,k)
    allowed=gap>=.003
    # Proposals may inherit selected-handle contact; the dense timed certificate
    # below enforces its phase, one-second deadline and permanent separation.
    lengths=torch.full_like(rows,width)
    hold=torch.arange(width,device=device)[None]<=release_handoff(p,q,lengths)[:,None]
    need=(~allowed.any(-1)) | hold
    if bool(need.any()):
        hm=need[:,:,None].expand(-1,-1,k).reshape(n,-1)
        ng=GripperTransitGeometry(nonhandle_scene,rows,model,aa).clearance(pp,qq,.0031,hm).reshape(n,width,k)
        allowed |= need[:,:,None] & (ng>=.003)
        if allow_initial_contacts is not None and bool(allow_initial_contacts.any()):
            geometry=GripperTransitGeometry(nonhandle_scene,rows,model,aa)
            inherited=geometry.initial_contact_screen(pp,qq,allow_initial_contacts,
                (p[:,0],q[:,0],a[:,0]),query_mask=hm).reshape(n,width,k)
            allowed |= need[:,:,None] & allow_initial_contacts[:,None,None] & inherited
    cost=(((lo[:,:,None]-candidates).clamp_min(0)+(candidates-hi[:,:,None]).clamp_min(0))*.06).square()
    cost=cost.masked_fill(~allowed,torch.inf)
    value=a.new_full((n,2,k),torch.inf)
    start=(candidates[:,0]-a[:,:1]).abs().argmin(-1)
    value[owner,0,start]=0
    parents=[]
    for t in range(1,width):
        prev=candidates[:,t-1,:,None];nxt=candidates[:,t,None,:]
        transition=(prev-nxt).square()*1e-5
        opening=(value[:,0,:,None]+transition).masked_fill(prev<nxt,torch.inf)
        closing=(value[:,:,:,None]+transition[:,None]).masked_fill((prev>nxt)[:,None],torch.inf).flatten(1,2)
        op,oi=opening.min(1);cl,ci=closing.min(1)
        value=torch.stack((op,cl),1)+cost[:,t,None]
        parents.append(torch.stack((oi,ci),1))
    end=(candidates[:,-1]-closed[:,None]).abs().argmin(-1)
    choices=value.gather(2,end[:,None,None].expand(-1,2,1))[:,:,0]
    phase=choices.argmin(-1);found=torch.isfinite(choices.amin(-1))
    nodes=[end]
    for parent in reversed(parents):
        previous=parent[owner,phase,nodes[-1]]
        phase=torch.where(phase==1,previous//k,0);nodes.append(previous%k)
    index=torch.stack(nodes[::-1],-1)
    seed=candidates.gather(-1,index[...,None])[...,0]
    seed[:,0],seed[:,-1]=a[:,0],closed
    return seed,found


def plan_release_route(planner,fsm,state,rows,end,end_q):
    """Start at inherited closed command; hold, release, withdraw, close."""
    from .ee_gradient_route import optimize_route, nlerp, QUERIES
    from .ee_release_guidance import ReleaseGuide
    from gr00t.rl.robot_control.ee_commands import ee_command_start
    from gr00t.rl.robot_control.ee_planning import plan_ee_path
    from gr00t.rl.auto_open.retract_guidance import RetractGuidance
    from gr00t.rl.robot_control.ee_commands import ee_command_route_state
    p0,q0=ee_command_start(state,rows,planner.planning_environment)
    p0,q0=p0.double(),q0.double()
    initial=state['gripper_command'][rows,0].double()
    opened,closed=fsm.q_open[rows].double(),fsm.q_closed[rows].double()
    lever=planner.joint_grasp_lever;lever.update(state)
    scene=planner.retract_scene;scene.update(state)
    nonhandle=planner.joint_grasp_scene;nonhandle.update(state)
    width=QUERIES;capacity=fsm.release_restore_path.capacity;dt=planner.planning_environment.dt
    recovery=getattr(fsm,'dagger_recovery_rows',None)
    recovery=None if recovery is None else recovery[rows]
    grow=recovery is not None and bool(recovery.any())
    u=torch.linspace(0,1,width,device=rows.device,dtype=torch.float64)[None]
    # Reuse the existing open-hand roadmap only to initialize one EE corridor.
    # Its aperture is a geometry probe, not the commanded release opening.
    geometry=GripperTransitGeometry(scene,rows,planner.joint_grasp_model,opened[:,None])
    local=ee_command_route_state(state,rows,planner.planning_environment)
    local['arm_joint_positions']=state['dof_pos'][rows][:,planner.arm_joint_ids]
    guidance=RetractGuidance(local,opened)
    points,quats,sizes,found=plan_ee_path(local,end,end_q,planner.joint_limits,geometry,geometry,
        dt=dt,node_sampler=guidance.sample_nodes,max_pose_nodes=160)
    # Compress one selected EE corridor; reserve the first quarter for release.
    t=((u-.25)/.75).clamp(0,1)*(sizes[:,None]-1)
    i=t.long().clamp_max(points.shape[1]-2);j=i+1;f=t-i
    def gather(v,ix):return v.gather(1,ix[...,None].expand(-1,-1,v.shape[-1]))
    p=torch.lerp(gather(points,i),gather(points,j),f[...,None])
    q=nlerp(gather(quats,i),gather(quats,j),f)
    p[:,0],p[:,-1]=p0,end;q[:,0],q[:,-1]=q0,end_q
    opening=(u/.25).clamp(0,1);closing=((u-.25)/.75).clamp(0,1)
    original=initial[:,None]+opening*(opened-initial)[:,None]+closing*(closed-opened)[:,None]
    a,comfort=aperture_comfort(p,q,original,rows,planner.joint_grasp_model,lever,opened,closed,grasp=False)
    a,configured=release_aperture_seed(p,q,a,rows,planner.joint_grasp_model,scene,nonhandle,opened,closed,comfort,original)
    # A failed DP has no usable backtracking solution. Keep the original
    # continuous aperture schedule as the optimizer's seed instead.
    a=torch.where(configured[:,None],a,original)
    length=torch.full_like(rows,width)
    guide=ReleaseGuide(planner.joint_grasp_model,scene,nonhandle,lever,rows,opened,closed,dt,
        local['root_states'].double(),local['arm_joint_positions'].double(),
        planner.joint_limits.double())
    # Initializers describe proposals, not path validity. Every evaluated
    # candidate remains eligible for the original full mesh/IK certificate.
    # One initial EE curve, at most 20 evaluations. Exact endpoint/hold commands persist.
    result=optimize_route(p,q,a,length,rows,planner.joint_grasp_model,scene,opened,closed,
        dt=dt,capacity=capacity,panel_index=planner.gpu_stage_constants['geometry']['panel_body_idx'],
        roots=local['root_states'].double(),joints=local['arm_joint_positions'].double(),
        joint_limits=planner.joint_limits.double(),fixed_prefix_fraction=.25,grow_output=grow,release_guide=guide)
    rp,rq,ra,rl=result
    capacity=rp.shape[1]
    valid=(rl<=capacity) & guide.mesh_valid & guide.inverse_valid
    scene._ee_release_last_metrics=dict(route_found=found.tolist(),configured=configured.tolist(),
        fits_capacity=(rl<=capacity).tolist(),mesh_clear=guide.mesh_valid.tolist(),
        inverse_checked=guide.inverse_checked.tolist(),inverse_valid=guide.inverse_valid.tolist(),
        admitted=valid.tolist())
    return rp,rq,ra,rl,valid,release_handoff(rp,rq,rl.clamp_max(capacity))
