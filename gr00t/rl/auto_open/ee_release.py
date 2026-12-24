"""Joint release/withdrawal proposals and phase-aware original-mesh certificates."""
import torch
from .ee_aperture import aperture_comfort

from .gripper_transit_geometry import GripperTransitGeometry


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
                       *, allow_initial_contacts=None, panel_index=None, handoff=None):
    """Certify one continuous path with the existing start-contact grace.

    The one-second clock starts at trajectory sample zero. A stationary opening
    prefix does not create a second exemption or restart the departure clock.
    Soft costs are independent of this predicate.
    """
    if allow_initial_contacts is None:
        allow_initial_contacts=torch.ones_like(rows,dtype=torch.bool)
    from .release_constraints import departure_checks
    clear=torch.ones_like(rows,dtype=torch.bool)
    for query_scene,margin,ignored in departure_checks(scene,nonhandle_scene,panel_index,handoff):
        geometry=GripperTransitGeometry(query_scene,rows,model,a)
        clear &= geometry.departure_clear(p,q,lengths,dt,allow_initial_contacts,
            margin=margin,ignored_prefix=ignored)
    end=(lengths-1).clamp(0,p.shape[1]-1)
    owner=torch.arange(len(rows),device=p.device)
    terminal=GripperTransitGeometry(scene,rows,model,a[owner,end,None])
    clear &= terminal.clear_at_margin(p[owner,end,None],q[owner,end,None],.0061).all(-1)
    return clear


@torch.no_grad()
def release_aperture_seed(p,q,a,rows,model,scene,nonhandle_scene,opened,closed,comfort,original=None,
                          *, allow_initial_contacts=None, lever=None):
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
    allowed=GripperTransitGeometry(scene,rows,model,aa).clear_at_margin(pp,qq,.0031,mask).reshape(n,width,k)
    # Proposals may inherit selected-handle contact; the dense timed certificate
    # below enforces its phase, one-second deadline and permanent separation.
    lengths=torch.full_like(rows,width)
    hold=torch.arange(width,device=device)[None]<=release_handoff(p,q,lengths)[:,None]
    need=(~allowed.any(-1)) | hold
    if bool(need.any()):
        hm=need[:,:,None].expand(-1,-1,k).reshape(n,-1)
        nonhandle_clear=GripperTransitGeometry(nonhandle_scene,rows,model,aa).clear_at_margin(pp,qq,.0031,hm).reshape(n,width,k)
        allowed |= need[:,:,None] & nonhandle_clear
        if allow_initial_contacts is not None and bool(allow_initial_contacts.any()):
            geometry=GripperTransitGeometry(nonhandle_scene,rows,model,aa)
            inherited=geometry.initial_contact_screen(pp,qq,allow_initial_contacts,
                (p[:,0],q[:,0],a[:,0]),query_mask=hm).reshape(n,width,k)
            allowed |= need[:,:,None] & allow_initial_contacts[:,None,None] & inherited
    cost=(((lo[:,:,None]-candidates).clamp_min(0)+(candidates-hi[:,:,None]).clamp_min(0))*.06).square()
    if lever is not None:
        # The aperture initializer scores actual jaw solids, even for cells
        # admitted by start-contact inheritance. It emits only one schedule.
        from copy import copy
        from .gripper_soft_objective import distance_penalty
        solid=copy(model);solid.fixed=getattr(model,'withdrawal_fixed',model.fixed)
        sample_owner=torch.arange(n,device=device)[:,None].expand(-1,width*k).reshape(-1)
        fg,mg,*_=lever.gaps(rows[sample_owner],solid,pp.reshape(-1,3),qq.reshape(-1,4),aa.reshape(-1),maximum_distance=.08)
        body=distance_penalty(torch.stack((fg,mg),-1)).sum(-1).reshape(n,width,k)
        cost=cost+body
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
    """Shared fixed-endpoint optimization with the in-place release exception."""
    from .ee_endpoint_route import plan_endpoint_route
    from .handle_constraints import horizontal_handle_reference
    state=horizontal_handle_reference(fsm,state)
    lever=planner.joint_grasp_lever;lever.update(state)
    scene=planner.retract_scene;scene.update(state)
    p,q,a,length,valid,guide=plan_endpoint_route(planner.joint_grasp_model,scene,lever,
        state,rows,end,end_q,fsm.q_closed[rows],fsm.q_open[rows],planner.arm_joint_ids,
        planner.joint_limits.double(),dt=planner.planning_environment.dt,
        capacity=fsm.release_restore_path.capacity,release=True,
        panel_index=planner.gpu_stage_constants['geometry']['panel_body_idx'])
    scene._ee_release_last_metrics=dict(
        main_objective_evaluations=guide.main_objective_evaluations,
        fits_capacity=length<=p.shape[1],mesh_clear=guide.mesh_valid,
        inverse_checked=guide.inverse_checked,inverse_valid=guide.inverse_valid,admitted=valid)
    return p,q,a,length,valid,guide.release_phase_samples
