"""Shared batched base/arm optimization; full geometry alone accepts a plan."""
from gr00t.rl.startup_timing import startup_phase, get_startup_timing
from dataclasses import dataclass
import time
import torch
import torch.nn.functional as F
from gr00t.rl.robot_control.collision_proxy import LayeredProxy, ProxyBatch, synchronize
from gr00t.rl.robot_control.pose_collision import RobotPoseCollision, wrapped_angle, rotate_z
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz
from gr00t.rl.robot_control.kinematics import _axis_rotation
from gr00t.rl.robot_control.robot_collision_model import arm_mask
from gr00t.rl.robot_control.precision import command_tensor
from gr00t.rl.robot_control.scene_collision import DistanceScene, SelectedScene
from gr00t.rl.robot_control.locomotion_geometry import GroundClipScene, locomotion_state


@dataclass
class JointRequest:
    env: object
    state: dict
    fullscene: object
    checker: object
    goals: torch.Tensor
    goal_mask: torch.Tensor
    phase: str
    ground_z: torch.Tensor
    q0: torch.Tensor
    target: torch.Tensor
    task: dict = None
    capacity: int = 4096
    ee_start: tuple | None = None
    ee_start_valid: torch.Tensor | None = None

    @property
    def model(self):
        return self.env._shared_robot_collision_model

    @property
    def start(self):
        return self.checker.departure_start


def compact_goals(goals, mask):
    """Keep real generated candidates in order, never turn padding into a goal."""
    order=(~mask).long().argsort(dim=1,stable=True)
    width=max(1,int(mask.sum(1).max()))
    order=order[:,:width]
    return goals.gather(1,order[...,None].expand(-1,-1,3)),mask.gather(1,order)


def _cover_approach_candidates(order,motion_score,score,valid,goal_count,*,seed_stride=4):
    """One raw and one optimized representative per goal; fill from the rank.

    Compact invalid padding after coverage so a row with fewer goals still
    spends all seven certificates on real hypotheses in a heterogeneous batch.
    """
    e,h=order.shape;device=order.device;per_goal=h//goal_count
    original=((torch.arange(h,device=device)%3!=0) if seed_stride==3 else (torch.arange(h,device=device)%4==1))[None].expand(e,-1)
    raw=motion_score.masked_fill(~original|~valid,float('inf')).reshape(e,goal_count,per_goal)
    optimized=(torch.arange(h,device=device)%(3 if seed_stride==3 else 2)==0)[None].expand(e,-1)
    aimed=score.masked_fill(~optimized,float('inf')).reshape(e,goal_count,per_goal)
    offsets=torch.arange(goal_count,device=device)[None]*per_goal
    raw_choice=torch.where(torch.isfinite(raw).any(-1),raw.argmin(-1),torch.ones_like(offsets))
    reserve=torch.stack((raw_choice+offsets,aimed.argmin(-1)+offsets),-1).flatten(1)
    remaining=~(order[:,:,None]==reserve[:,None]).any(-1)
    preferred=torch.cat((reserve,order[remaining].reshape(e,h-reserve.shape[1])),1)
    compact=(~valid.gather(1,preferred)).long().argsort(dim=1,stable=True)
    return preferred.gather(1,compact)


def _goal_indices(bank, mask, clear, cost, start, forward):
    """Vectorized primary + straight/left/right recovery, shared by all scenes."""
    e,g=mask.shape;rr=torch.arange(e,device=bank.device)
    free=clear&mask
    coarse=~free.any(1)
    free=torch.where(coarse[:,None],mask&(cost<=cost.masked_fill(~mask,float('inf')).amin(1,keepdim=True)+.04**2),free)
    delta=bank[...,:2]-start[:,None,:2];yaw=wrapped_angle(bank[...,2]-start[:,None,2])
    effort=torch.maximum(delta.norm(dim=-1)/.25,yaw.abs()/.4)
    primary=torch.where(coarse[:,None],cost,effort).masked_fill(~free,float('inf')).argmin(1)
    heading=torch.atan2(forward[:,1],forward[:,0]);angle=wrapped_angle(bank[...,2]-heading[:,None])
    candidates=[primary,torch.zeros_like(primary)]
    valid=[mask[rr,primary],mask[:,0]]
    for side in (1,-1):
        members=mask&(angle*side>.1)
        candidates.append(members.long().argmax(1));valid.append(members.any(1))
    candidates=torch.stack(candidates,1);valid=torch.stack(valid,1)
    # Complete a sparse fallback bank in original order, bounded to three entries.
    # For normal 47-goal banks straight and both turn sides already fill it.
    for index in range(min(g,3)):
        fallback_count=valid[:,1:].sum(1)
        missing=fallback_count<3
        duplicate=((candidates[:,1:]==index)&valid[:,1:]).any(1)
        slot=(~valid[:,1:]).long().argmax(1)+1
        put=missing&~duplicate&mask[:,index]
        candidates[rr[put],slot[put]]=index;valid[rr[put],slot[put]]=True
    for k in range(1,4):
        valid[:,k]&=~((candidates[:,k,None]==candidates[:,:k])&valid[:,:k]).any(1)
    width=max(1,int(valid.sum(1).max()))
    order=(~valid).long().argsort(dim=1,stable=True)[:,:width]
    return candidates.gather(1,order),valid.gather(1,order)


@startup_phase('planning.prepare_maps')
def prepare(request):
    """Build passive maps once; all optimization work then batches environments."""
    f=request;device=f.start.device;e=len(f.start)
    get_startup_timing().mark('planning_request',phase=f.phase,environments=e,goal_slots=f.goals.shape[1],capacity=f.capacity)
    f.checker.proxy_ground_z=f.ground_z
    allowed=f.goal_mask.clone()
    rr,gg=torch.where(allowed)
    if f.phase=='approach' and len(rr):
        allowed[rr,gg]&=f.checker.clear(rr,f.goals[rr,gg].float().double(),sampling_margin=.005)
    if f.phase=='approach':
        from .approach_escape import initial_body_contact
        f.initial_body_contact=initial_body_contact(f)
    f.admitted_mask=allowed
    clearance_preference=f.phase=='approach' and 'gaze_target_world' in (getattr(f,'task',None) or {})
    if clearance_preference:
        from gr00t.rl.auto_open.approach_clearance import score_goal_clearance
        score_goal_clearance(f,allowed)
    f.bank,f.bank_mask=compact_goals(f.goals,allowed)
    if f.phase=='approach':
        from gr00t.rl.auto_open.approach_goal_selection import goal_order
        compact_order=(~allowed).long().argsort(dim=1,stable=True)[:,:f.bank.shape[1]]
        clearance=(f.goal_clearance_cost.gather(1,compact_order)
                   if clearance_preference else None)
        order=goal_order(f.bank,f.bank_mask,start=f.start,
                         facing_yaw=(getattr(f,'task',None) or {}).get('base_facing_yaw_world'),
                         clearance_cost=clearance,
                         handle_position=(getattr(f,'task',None) or {}).get('gaze_target_world'))
        f.bank=f.bank.gather(1,order[...,None].expand(-1,-1,3))
        f.bank_mask=f.bank_mask.gather(1,order)
    f.bank=torch.where(f.bank_mask[...,None],f.bank,f.start[:,None].to(f.bank))
    geometry_checker=RobotPoseCollision.from_env(f.env,f.state,f.fullscene)
    geometry_checker.proxy_ground_z=f.ground_z
    endpoint_checker=geometry_checker
    if f.phase=='traversal':
        middle_state=dict(f.state);middle_state['dof_pos']=f.state['dof_pos'].clone()
        middle_state['dof_pos'][:,f.env.arm_joint_ids]=f.target.to(middle_state['dof_pos'])
        endpoint_checker=RobotPoseCollision.from_env(f.env,middle_state,f.fullscene)
        endpoint_checker.proxy_ground_z=f.ground_z
    f.endpoint_maps=[]
    bands=[(-.05,.05),(.05,.15),(.15,.30),(.30,.50),(.50,.80),(.80,1.25)]
    # This loop converts heterogeneous CAD assets once. It does not solve or
    # verify environment trajectories; those operations use packed GPU tensors.
    for row in range(e):
        goals=f.bank[row,f.bank_mask[row]]
        if f.phase=='approach':goals=goals[:3]
        if not len(goals):goals=f.start[row:row+1]
        f.endpoint_maps.append(LayeredProxy(endpoint_checker,torch.tensor([row],device=device),f.start[row:row+1],goals,bands=bands,align_grid=f.phase=='approach'))
    proxy=ProxyBatch(f.endpoint_maps)
    if f.phase=='traversal':
        probe=f.bank.float().clone();probe[...,:2]-=proxy.anchor[:,None].float()
        gaps=proxy.gaps(probe[:,:,None]);mask=proxy.mask[:,:,None,None]
        clear=gaps.masked_fill(~mask,float('inf')).amin((1,3,4))>=.08
        cost=((.08-gaps).clamp_min(0).square()*mask).sum((1,3,4))/mask.sum((1,3,4)).clamp_min(1)
        f.selected,f.selected_mask=_goal_indices(f.bank,f.bank_mask,clear,cost,f.start,f.task['forward'])
        atlas=f.bank.gather(1,f.selected[...,None].expand(-1,-1,3))
        f.planning_maps=[]
        for row in range(e):
            f.planning_maps.append(LayeredProxy(geometry_checker,torch.tensor([row],device=device),f.start[row:row+1],atlas[row,f.selected_mask[row]] if f.selected_mask[row].any() else f.start[row:row+1],bands=bands))
    else:
        width=min(3,f.bank.shape[1]);f.selected=torch.arange(width,device=device)[None].expand(e,-1)
        f.selected_mask=f.bank_mask[:,:width];f.planning_maps=f.endpoint_maps


def fk_boxes(model,joints):
    """Differentiable FP32 FK; CPU loops are over fixed robot joints, never envs."""
    t=[torch.eye(4,device=joints.device,dtype=joints.dtype).expand(len(joints),4,4)]
    for parent,joint,axis,first,second in model.joints:
        r=torch.eye(4,device=joints.device,dtype=joints.dtype).repeat(len(joints),1,1)
        if joint>=0:r[:,:3,:3]=_axis_rotation(joints[:,joint],axis,joints.dtype)
        t.append(t[parent]@first.to(joints)@r@second.to(joints))
    tf=torch.stack(t,1)[:,model.body_indices]
    c=(tf[...,:3,:3]@model.local_center.to(joints)[None,...,None]).squeeze(-1)+tf[...,:3,3]
    a=tf[...,:3,:3]@model.local_axes.to(joints)
    return c,a


def dense_joint_clock(base,joints,dt,*,linear_speed=.25,angular_speed=.4,joint_speed=1.,capacity=4096):
    """Retime both channels together so neither base nor joints exceed limits."""
    db=base[:,1:]-base[:,:-1];db[...,2]=wrapped_angle(db[...,2]);dq=joints[:,1:]-joints[:,:-1]
    duration=torch.maximum(db[...,:2].norm(dim=-1)/linear_speed,db[...,2].abs()/angular_speed)
    duration=torch.maximum(duration,dq.abs().amax(-1)/joint_speed)
    steps=(duration/dt).ceil().long().clamp_min(1);ends=steps.cumsum(-1);length=ends[:,-1]+1;T=min(capacity,int(length.max()))
    times=torch.arange(T,device=base.device)[None].expand(len(base),-1).contiguous();segment=torch.searchsorted(ends.contiguous(),times,right=True).clamp_max(base.shape[1]-2)
    fraction=((times-(ends-steps).gather(1,segment))/steps.gather(1,segment)).clamp(0,1).to(base)
    b=base[:,:-1].gather(1,segment[...,None].expand(-1,-1,3))+fraction[...,None]*db.gather(1,segment[...,None].expand(-1,-1,3))
    q=joints[:,:-1].gather(1,segment[...,None].expand(-1,-1,6))+fraction[...,None]*dq.gather(1,segment[...,None].expand(-1,-1,6))
    b=torch.where((times>=length[:,None]-1)[...,None],base[:,-1,None],b);q=torch.where((times>=length[:,None]-1)[...,None],joints[:,-1,None],q)
    return command_tensor(b),command_tensor(q),length



def _inverse_offsets(f, active, directions, depths):
    """Solve every environment's withdrawal seeds in one IK tensor batch."""
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from gr00t.rl.robot_control.pose_planning import solve_pose_targets
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    roots=f.state['root_states'][active];q0=f.q0[active].double();e,k=directions.shape[:2]
    p,r,_=b2z1_gripper_pose_and_jacobian(roots[:,:3].double(),roots[:,[4,5,6,3]].double(),q0)
    inverse=solve_pose_targets((p[:,None]-depths[None,:,None]*directions.double()).flatten(0,1),
        _matrix_to_quaternion_wxyz(r)[:,None].expand(-1,k,-1).flatten(0,1),
        base_position_world=roots[:,None,:3].double().expand(-1,k,-1).flatten(0,1),
        base_orientation_world_xyzw=roots[:,None,[4,5,6,3]].double().expand(-1,k,-1).flatten(0,1),
        initial_arm_joint_positions=q0[:,None].expand(-1,k,-1).flatten(0,1),
        joint_limits=f.env.dof_pos_limits[f.env.arm_joint_ids].double())
    result=inverse.arm_joint_positions.float().reshape(e,k,6)
    result=torch.where(inverse.exact.reshape(e,k,1),result,q0[:,None].float());result[:,0]=q0.float()
    return result


@startup_phase('planning.optimize_joint')
def optimize_joint(f, active, *, iterations, recovery=False):
    """One Adam solve over environment × goal × base/arm seed, with no env solve loop."""
    started=time.perf_counter();device=f.start.device;e=len(active)
    proxy=ProxyBatch([f.planning_maps[i] for i in active.cpu().tolist()])
    if f.phase=='approach':
        # Larger but still bounded temporary batches reduce checkpoint/kernel
        # dispatch. The sampled points and gradients are unchanged.
        proxy.volume_workspace_elements=2097152
        # Retain the identical volume graph when memory permits. Checkpoint
        # recomputation and its compiler startup are unnecessary on this path.
        proxy.checkpoint_volume_queries=(torch.device(device).type=='cuda'
            and torch.cuda.mem_get_info(device)[0]<8*1024**3)
    selected=f.selected[active];selected_mask=f.selected_mask[active].clone()
    if f.phase=='traversal':
        if recovery:
            if iterations>0:selected_mask[:,0]=False
        else:selected_mask[:,1:]=False
    goals=f.bank[active[:,None],selected]
    goals,goal_mask=compact_goals(goals,selected_mask)
    # Drop excluded primary before initialization, preserving the previous
    # recovery bank's exact seed ordering rather than optimizing duplicate work.
    if recovery and iterations>0:
        nonempty=goal_mask.sum(1);width=max(1,int(nonempty.max()))
        goals,goal_mask=goals[:,:width],goal_mask[:,:width]
    gcount=goals.shape[1];rr=torch.arange(e,device=device)
    start=f.start[active].float().clone();start[:,:2]-=proxy.anchor.float()
    gg=goals.float().clone();gg[...,:2]-=proxy.anchor[:,None].float();gg[...,2]=start[:,None,2]+wrapped_angle(gg[...,2]-start[:,None,2])
    broad=iterations>0;portal=broad and f.phase=='traversal';seeds=(8 if portal else (5 if f.phase=='approach' else 6)) if broad else 3
    shifts=gg.new_tensor([0.,.5,-.5]+([0.,0.,0.] if broad else [])+([0.,0.] if portal else []))
    fraction=torch.linspace(0,1,13,device=device);K=len(fraction)
    g=gg[:,:,None].expand(-1,-1,seeds,-1).reshape(e,-1,3);h=g.shape[1]
    base=torch.lerp(start[:,None,None],g[:,:,None],fraction[None,None,:,None])
    delta=g[...,:2]-start[:,None,:2];tan=torch.stack((-delta[...,1],delta[...,0]),-1)/delta.norm(dim=-1,keepdim=True).clamp_min(.1)
    base[...,:2]+=tan[:,:,None]*shifts[:seeds].repeat(gcount)[None,:,None,None]*torch.sin(torch.pi*fraction)[None,None,:,None]
    if broad:
        bumps=gg.new_tensor([0.,0.,0.,1.5,-1.5,1.5]+([0.,0.] if portal else []))[:seeds].repeat(gcount)
        base[...,2]+=bumps[None,:,None]*torch.sin(torch.pi*fraction)[None,None]
    q0=getattr(f,'planning_q0',f.q0)[active].float();target=f.target[active].float()
    initialq=torch.lerp(q0[:,None,None],target[:,None,None],fraction[None,None,:,None]).expand(e,h,-1,-1).clone()
    if portal:
        shaped=base.reshape(e,gcount,seeds,K,3);alpha=fraction[None,None,:,None]
        st=start[:,None,None];end=gg[:,:,None]
        shaped[:,:,3,:,:2]=torch.lerp(st[...,:2],end[...,:2],((alpha-.25)/.75).clamp(0,1))
        shaped[:,:,3,:,2]=torch.lerp(st[...,2],end[...,2],(fraction*4).clamp(0,1)[None,None])
        forward=f.task['forward'][active,:2].float();tangent=torch.stack((-forward[:,1],forward[:,0]),-1)
        aligned=start[:,None,:2]+((gg[...,:2]-start[:,None,:2])*tangent[:,None]).sum(-1,keepdim=True)*tangent[:,None]
        shaped[:,:,4,:,:2]=torch.where(alpha<=.5,torch.lerp(st[...,:2],aligned[:,:,None],(alpha*2).clamp(0,1)),torch.lerp(aligned[:,:,None],end[...,:2],((alpha-.5)*2).clamp(0,1)))
        shaped[:,:,4,:,2]=torch.lerp(st[...,2],end[...,2],(fraction*2).clamp(0,1)[None,None])
        back=start[:,:2]-forward*.35
        shaped[:,:,5,:,:2]=torch.where(alpha<=.5,torch.lerp(st[...,:2],back[:,None,None],(alpha*4).clamp(0,1)),torch.lerp(back[:,None,None],end[...,:2],((alpha-.5)*2).clamp(0,1)))
        shaped[:,:,5,:,2]=torch.lerp(st[...,2],end[...,2],((fraction-.25)*4).clamp(0,1)[None,None])
        gate=(f.task['plane'][active,:2]-proxy.anchor).float()+f.task['offset'][active,None].float()*tangent
        heading=torch.atan2(forward[:,1],forward[:,0]);heading=start[:,2]+wrapped_angle(heading-start[:,2]);radius=f.checker.radius[active].float().clamp_min(.1)
        entry=torch.cat((gate-forward*radius[:,None],heading[:,None]),-1)
        for slot,scale in ((6,.5),(7,.8)):
            crossing=torch.cat((gate+forward*(radius*scale)[:,None],heading[:,None]),-1)
            first=torch.lerp(start[:,None],entry[:,None],(fraction*3).clamp(0,1)[None,:,None])
            second=torch.lerp(entry[:,None],crossing[:,None],((fraction-1/3)*3).clamp(0,1)[None,:,None])
            last=torch.lerp(crossing[:,None,None],end,((fraction-2/3)*3).clamp(0,1)[None,None,:,None])
            shaped[:,:,slot]=torch.where((fraction<1/3)[None,None,:,None],first[:,None],torch.where((fraction<2/3)[None,None,:,None],second[:,None],last))
        initialq.reshape(e,gcount,seeds,K,6)[:,:,6:8]=torch.lerp(q0[:,None],target[:,None],(fraction*3).clamp(0,1)[None,:,None])[:,None,None]
        heading_vector=torch.stack((start[:,2].cos(),start[:,2].sin(),start[:,2]*0),-1)
        directions=torch.cat((f.task['forward'][active,None].expand(-1,3,-1),heading_vector[:,None].expand(-1,3,-1)),1)
        escape=_inverse_offsets(f,active,directions,q0.new_tensor([0.,.10,.25,.10,.25,.15]).double())
        escape=torch.cat((escape,escape[:,1:3]),1)
        intermediate=escape.repeat(1,gcount,1)[:,:,None]
        first=torch.lerp(q0[:,None,None],intermediate,(fraction*4).clamp(0,1)[None,None,:,None])
        second=torch.lerp(intermediate,target[:,None,None],((fraction-.25)/.75).clamp(0,1)[None,None,:,None])
        escaped=torch.where((fraction<=.25)[None,None,:,None],first,second)
        shaped_escape=escaped.reshape(e,gcount,seeds,K,6);retreat=escape[:,None,6:8,None]
        opening=torch.lerp(q0[:,None,None,None],retreat,(fraction/.15).clamp(0,1)[None,None,None,:,None])
        stowing=torch.lerp(retreat,target[:,None,None,None],((fraction-.15)/.4).clamp(0,1)[None,None,None,:,None])
        shaped_escape[:,:,6:8]=torch.where((fraction<=.15)[None,None,None,:,None],opening,stowing)
        initialq=torch.stack((initialq,escaped),2).reshape(e,h*2,K,6)
        base=base.repeat_interleave(2,1);g=g.repeat_interleave(2,1);h*=2
    elif f.phase=='approach':
        if broad:
            shaped=base.reshape(e,gcount,seeds,K,3)
            alpha=fraction[None,None,:,None]
            st=start[:,None,None];end=gg[:,:,None]
            # Translation before yaw avoids sweeping a contacting leg sideways.
            shaped[:,:,3,:,:2]=torch.lerp(st[...,:2],end[...,:2],alpha)
            shaped[:,:,3,:,2]=torch.lerp(st[...,2],end[...,2],((fraction-.5)*2).clamp(0,1)[None,None])
            # Explicit departure away from the destination before approaching.
            direction=(gg[...,:2]-start[:,None,:2]);direction=direction/direction.norm(dim=-1,keepdim=True).clamp_min(.1)
            retreat=start[:,None,:2]-direction*.20
            shaped[:,:,4,:,:2]=torch.where(alpha<=.25,torch.lerp(st[...,:2],retreat[:,:,None],(alpha*4).clamp(0,1)),torch.lerp(retreat[:,:,None],end[...,:2],((alpha-.25)/.75).clamp(0,1)))
            shaped[:,:,4,:,2]=torch.lerp(st[...,2],end[...,2],((fraction-.25)/.75).clamp(0,1)[None,None])
        if broad:
            from .approach_escape import lateral_seeds
            base=lateral_seeds(base.reshape(e,gcount,seeds,K,3),start,gg,fraction,f.initial_body_contact[active]).reshape(e,-1,K,3)
            from .approach_route_seeds import route_seeds
            base=route_seeds(f,active,base.reshape(e,gcount,seeds,K,3),start,gg,available=goal_mask).reshape(e,-1,K,3)
        heading=torch.stack((start[:,2].cos(),start[:,2].sin(),start[:,2]*0),-1)
        seedq=_inverse_offsets(f,active,heading[:,None].expand(-1,3,-1),q0.new_tensor([0.,.05,.15]).double())
        seedids=torch.arange(seeds,device=device)%3
        ends=seedq[:,seedids].repeat(1,gcount,1)
        initialq=torch.lerp(q0[:,None,None],ends[:,:,None],(fraction*3).clamp_max(1)[None,None,:,None])
        if broad:
            from .approach_escape import hold_departure_arm
            initialq=hold_departure_arm(initialq,initialq,f.initial_body_contact[active],fraction,gcount,seeds)
    valid_hyp=goal_mask.repeat_interleave(seeds*(2 if portal else 1),1)
    n=e*h;owner=torch.arange(e,device=device).repeat_interleave(h)
    st=start[owner];root=f.state['root_states'][active][owner];initial=f.state['dof_pos'][active][owner]
    qstart=q0[owner];qtarget=target[owner];g=g.flatten(0,1);base=base.flatten(0,1);initialq=initialq.flatten(0,1)
    gaze = f.phase == 'approach' and f.task is not None and 'gaze_target_world' in f.task
    if gaze:
        from gr00t.rl.auto_open.approach_gaze import seed_gaze, gaze_cost, posture_cost, collision_prioritized_gradients
        # Five aimed seeds per goal share ONE solve; original branches remain proposals.
        aimed = seed_gaze(f, active[owner], base, initialq, proxy.anchor[owner])
        if broad:
            from .approach_escape import hold_departure_arm
            aimed=hold_departure_arm(aimed,initialq,f.initial_body_contact[active],fraction,gcount,seeds)
        # Optimize the aimed arm branch once. Keep both original arm branches
        # as proposal witnesses; duplicating the same body solve is unnecessary.
        original_base, original_commands = base.clone(), initialq.clone()
        initialq = aimed
        gaze_owners = active[owner]
        initial_base, initial_commands = base.clone(), initialq.clone()
    optimized_hypotheses=h
    continuous=f.phase=='traversal'
    bvar=torch.nn.Parameter((base[:,1:] if continuous else base[:,1:-1]).clone());qvar=torch.nn.Parameter(initialq[:,1:].clone())
    optimizer_started=time.perf_counter()
    if iterations and f.phase=='approach':
        from .approach_optimizer import JointAdam
        optimizer=JointAdam((bvar,qvar),(.03,.025))
    else:
        optimizer=torch.optim.Adam([{'params':[bvar],'lr':.03},{'params':[qvar],'lr':.025}]) if iterations else None
    optimizer_ready=time.perf_counter()
    from gr00t.rl.robot_control.rigid_link_proposal import rigid_link_proxy
    from gr00t.rl.robot_control.volume_proxy_sampling import box_volume_samples
    model=rigid_link_proxy(f.model);ids=f.env.arm_joint_ids;arm=arm_mask(model,f.env)
    offsets,point_owner,cover_radius=box_volume_samples(model.half.float(),.04)
    collider_margin=torch.where(arm,root.new_full(arm.shape,.025 if f.phase=='approach' else .08),root.new_full(arm.shape,.08))
    pointmargin=collider_margin[point_owner]+cover_radius[point_owner];limits=f.env.dof_pos_limits[ids].float()
    yaw0=_yaw_from_wxyz(root[:,3:7]);normq=root[:,None,3:7]
    def paths():
        b=torch.cat((st[:,None],bvar),1) if continuous else torch.cat((st[:,None],bvar,g[:,None]),1)
        q=torch.cat((qstart[:,None],qvar),1)
        if continuous:q=torch.cat((q[:,:-1],qtarget[:,None]),1)
        return b,q
    def collision(b,q):
        T=25;b=F.interpolate(b.transpose(1,2),size=T,mode='linear',align_corners=True).transpose(1,2);q=F.interpolate(q.transpose(1,2),size=T,mode='linear',align_corners=True).transpose(1,2)
        full=initial[:,None].expand(-1,T,-1).flatten(0,1).float().clone();full[:,ids]=q.reshape(-1,6)
        c,a=fk_boxes(model,full);points=c[:,point_owner]+torch.einsum('npij,pj->npi',a[:,point_owner],offsets)
        points=_quat_rotate(normq.repeat_interleave(T,0),points);points=rotate_z(points,(b[...,2]-yaw0[:,None]).reshape(-1,1))
        points=points.reshape(n,T,-1,3);points[...,:2]+=b[:,:,:2,None].transpose(-1,-2);points[...,2]+=root[:,None,None,2]
        gaps=proxy.volume_gaps(points.reshape(e,h,T,-1,3)).reshape(n,T,-1)
        deficit=(pointmargin[None,None]-gaps).clamp_min(0);squared=deficit.new_zeros((n,T-1,len(model.half)))
        squared.scatter_reduce_(2,point_owner[None,None].expand(n,T-1,-1),deficit[:,1:].square(),reduce='amax',include_self=False)
        body=squared[:,:,~arm].amax(-1).mean(-1);manipulator=squared[:,:,arm].amax(-1).mean(-1)
        if continuous:
            forward=f.task['forward'][active][owner,:2].float();tangent=torch.stack((-forward[:,1],forward[:,0]),-1)
            plane=(f.task['plane'][active,:2]-proxy.anchor).float()[owner]
            relative=b[...,:2]-plane[:,None];depth=(relative*forward[:,None]).sum(-1)
            away=f.task['away'][active][owner].float();side=(relative*tangent[:,None]).sum(-1)*away[:,None]
            baseline=torch.minimum(f.task['offset'][active][owner].float()*away,away.new_zeros(away.shape))
            side_cost=((baseline[:,None]-side).clamp_min(0)*torch.sigmoid(depth/.02)).square().mean(-1)
            body+=torch.where(f.task['pull'][active][owner],torch.zeros_like(side_cost),side_cost)
            terminal_depth=((points[:,-1,:,:2]-plane[:,None])*forward[:,None]).sum(-1).amin(-1)
            body+=(.11-terminal_depth).clamp_min(0).square()
        return body+manipulator
    iteration_started=time.perf_counter()
    with torch.enable_grad():
        for _ in range(iterations):
            optimizer.zero_grad(set_to_none=True);b,q=paths();col=collision(b,q)
            bv=b[:,1:]-b[:,:-1];qv=q[:,1:]-q[:,:-1]
            motion=bv[...,:2].square().sum((1,2))*.5+(bv[:,1:]-bv[:,:-1]).square().sum((1,2))*2+qv.square().sum((1,2))*.08+(q[:,-1]-qtarget).square().sum(1)*(.008 if gaze else .08)
            turn=wrapped_angle(bv[...,2]);duration=torch.maximum(bv[...,:2].norm(dim=-1)/.25,turn.abs()/.4)
            duration=torch.maximum(duration,qv.abs().amax(-1));motion+=turn.square().sum(-1)*.25+duration.sum(-1)*.03
            if continuous:
                diff=b[:,-1]-g;diff=torch.cat((diff[:,:2],wrapped_angle(diff[:,2:3])),1);motion+=diff.square().sum(-1)*.2
            if gaze:
                collision_gradient = torch.autograd.grad((col*valid_hyp.flatten()).sum(), (bvar,qvar), retain_graph=True)
                smooth_gradient = torch.autograd.grad((motion*valid_hyp.flatten()).sum(), (bvar,qvar), retain_graph=True)
                main = tuple(a*600+b for a,b in zip(collision_gradient,smooth_gradient))
                aim = gaze_cost(f, gaze_owners, b, q, proxy.anchor[owner])
                comfort = posture_cost(f, q, owners=gaze_owners, base=b, anchor=proxy.anchor[owner])
                secondary = torch.autograd.grad(((aim*4. + comfort*.4)*valid_hyp.flatten()).sum(), (bvar,qvar))
                gradients = collision_prioritized_gradients(main, secondary, collision_gradient)
                for variable, gradient in zip((bvar,qvar), gradients):
                    variable.grad = gradient
            else:
                ((col*600+motion)*valid_hyp.flatten()).sum().backward()
            optimizer.step()
            with torch.no_grad():
                # The steady inverse enforces the same 1mrad interior margin.
                inward=.001 if gaze else 0.
                qvar.clamp_(limits[:,0]+inward,limits[:,1]-inward)
    iterations_finished=time.perf_counter()
    with torch.no_grad():
        b,q=paths();cost=collision(b,q)
        if gaze:
            raw_cost = collision(original_base, original_commands)
            aimed_cost = collision(initial_base, initial_commands)
            b = torch.stack((b,original_base,initial_base),1).flatten(0,1)
            q = torch.stack((q,original_commands,initial_commands),1).flatten(0,1)
            cost = torch.stack((cost,raw_cost,aimed_cost),1).flatten()
            owner = owner.repeat_interleave(3); gaze_owners = gaze_owners.repeat_interleave(3)
            valid_hyp = valid_hyp.repeat_interleave(3,1); h *= 3
        delta=b[:,1:]-b[:,:-1];turn=wrapped_angle(delta[...,2]).abs();dq=(q[:,1:]-q[:,:-1]).abs().amax(-1)
        duration=torch.maximum(torch.maximum(delta[...,:2].norm(dim=-1)/.25,turn/.4),dq).sum(-1);distance=delta[...,:2].norm(dim=-1).sum(-1)
        quality=duration+.5*turn.sum(-1)+.5*distance
        if gaze:
            aim_score = gaze_cost(f, gaze_owners, b, q, proxy.anchor[owner])
            # Rank proxy-feasible aiming paths without a hard duration cutoff.
            score=torch.where(cost<=1e-4, aim_score*10.+posture_cost(f, q, owners=gaze_owners, base=b, anchor=proxy.anchor[owner])+quality*.02,
                              1000.+cost*1000.+quality)
        else:
            score=torch.where(cost<=1e-4,quality,1000.+cost*1000.+quality)
        score=score.reshape(e,h).masked_fill(~valid_hyp,float('inf'))
        order=score.argsort(1)
        if gaze:
            # Cover each goal without letting padded goals consume certificates.
            motion_score=(aim_score*10.+posture_cost(f,q,owners=gaze_owners,base=b,anchor=proxy.anchor[owner])+quality*.02+cost*600.).reshape(e,h)
            order=_cover_approach_candidates(order,motion_score,score,valid_hyp,gcount,seed_stride=3)
        flat=(order+rr[:,None]*h).flatten();b=b.double();b[...,:2]+=proxy.anchor[owner,None];b,q=b[flat],q[flat]
        poses,commands,length=dense_joint_clock(b,q.double(),float(f.env.dt),capacity=f.capacity-(64 if continuous else 0))
    from gr00t.rl.auto_open.approach_recovery import prepend
    poses,commands,length=prepend(f,active[owner][flat],poses,commands,length)
    valid_hyp=valid_hyp.gather(1,order)&(length.reshape(e,h)<=f.capacity)
    synchronize(device)
    return poses.reshape(e,h,-1,3),commands.reshape(e,h,-1,6),length.reshape(e,h),valid_hyp,cost.reshape(e,h).gather(1,order),dict(optimization_s=time.perf_counter()-started,seed_initialization_s=optimizer_started-started,optimizer_initialization_s=optimizer_ready-optimizer_started,iteration_s=iterations_finished-iteration_started,volume_workspace_elements=getattr(proxy,"volume_workspace_elements",262144),volume_checkpoint=getattr(proxy,"checkpoint_volume_queries",True),hypotheses_per_environment=optimized_hypotheses,candidate_paths_per_environment=h,iterations=iterations,environments=e)

@startup_phase('planning.make_request')
def make_request(env,state,rows,scene,goals,goal_mask,*,phase,ground_z,target=None,
                 goal_scene=None,task=None,capacity=4096):
    """Adapt task inputs once; scene ownership stays explicit through every query."""
    local=locomotion_state(env,state,rows)
    fullscene=GroundClipScene(SelectedScene(scene,rows),ground_z)
    prediction=fullscene if goal_scene is None else GroundClipScene(SelectedScene(goal_scene,rows),ground_z)
    checker=RobotPoseCollision.from_env(env,local,DistanceScene(prediction))
    from gr00t.rl.robot_control.pose_collision import approach_pose_collision_margin
    checker.margin=approach_pose_collision_margin(local['root_states'])
    mask=~arm_mask(env._shared_robot_collision_model,env)
    checker.corners=checker.corners[:,mask];checker.nonfoot=checker.nonfoot[mask]
    checker.radius=checker.corners[...,:2].norm(dim=-1).amax((1,2))
    q0=local['dof_pos'][:,env.arm_joint_ids] if phase=='approach' else env.arm_joint_safety_targets[rows]
    goal_mask=goal_mask&torch.isfinite(goals).all(-1)
    request=JointRequest(env,local,fullscene,checker,goals,goal_mask,phase,ground_z,
                         q0,q0 if target is None else target,task=task,capacity=capacity)
    if phase=='traversal':
        from gr00t.rl.robot_control.ee_commands import ee_command_start
        request.traversal_ee_start=ee_command_start(state,rows,env)
    if phase=='approach':
        from gr00t.rl.auto_open.approach_reference import inherit_start
        inherit_start(request,state,rows)
    return request


@dataclass
class JointPlan:
    timeline: object
    commands: torch.Tensor
    valid: torch.Tensor
    goal: torch.Tensor
    report: dict


@torch.inference_mode(False)
@startup_phase('planning.joint_routes')
def plan_joint_routes(f,*,environment_batch_size=4):
    """Bounded common policy: optimize jointly, accept with original CAD sweeps.

    Heterogeneous map conversion is preprocessing. Numerical solves and full
    acceptance span multiple environments, hypotheses and intervals on GPU.
    Memory tiles contain up to four environments; no per-environment solver.
    """
    from gr00t.rl.robot_control.base_trajectory import BasePoseTrajectory
    from gr00t.rl.auto_open.joint_trajectory_acceptance import certify
    device=f.start.device;e=len(f.start);started=time.perf_counter()
    timeline=BasePoseTrajectory(e,device,capacity=f.capacity)
    commands=f.q0[:,None].float().expand(-1,f.capacity,-1).clone()
    if f.phase=='traversal':
        ee_positions=f.start.new_zeros(e,f.capacity,3).float()
        ee_orientations=f.start.new_zeros(e,f.capacity,4).float()
        preset_start=torch.full((e,),-1,device=device,dtype=torch.long)
    valid=torch.zeros(e,device=device,dtype=torch.bool);goal=f.start.float().clone()
    attempts=torch.zeros(e,device=device,dtype=torch.long);checks=torch.zeros_like(attempts)
    has_goal=f.goal_mask.any(1)
    report=dict(body_route_available=torch.zeros_like(has_goal),body_route_candidates=attempts,
                trajectory_rejections=checks,planning_valid=valid,
                candidate_budget_exhausted=~valid,endpoint_available=has_goal.clone(),optimizer_batches=[],
                arm_endpoint_rejections=torch.zeros_like(attempts),waypoint_rejections=torch.zeros_like(attempts))
    start_valid=getattr(f,'ee_start_valid',None)
    if start_valid is None:start_valid=torch.ones_like(has_goal)
    report['ee_start_valid']=start_valid
    if hasattr(f,'ee_start_diagnostics'):
        report['ee_start_diagnostics']={key:value.detach().cpu().tolist()
                                        for key,value in f.ee_start_diagnostics.items()}
    if f.phase=='traversal':
        report.update(ee_positions=ee_positions,ee_orientations=ee_orientations,preset_start_tick=preset_start)
    if not (has_goal&start_valid).any():return JointPlan(timeline,commands,valid,goal,report)
    with torch.enable_grad():
        prepare(f)
        if hasattr(f,'clearance_scoring_work'):
            report['clearance_scoring_work']=f.clearance_scoring_work
            report['goal_clearance_lower_m']=f.goal_clearance_lower_m.detach().cpu().tolist()
            report['goal_clearance_cost']=f.goal_clearance_cost.detach().cpu().tolist()
        report['endpoint_available']=f.bank_mask.any(1)
        rounds=((0,False),(60,False),(0,True),(60,True)) if f.phase=='traversal' else ((24,False),)
        for iterations,recovery in rounds:
            pending=torch.where(~valid&f.bank_mask.any(1)&start_valid)[0]
            if recovery:pending=pending[(f.selected_mask[pending].sum(1)>1)]
            if not len(pending):break
            for begin in range(0,len(pending),environment_batch_size):
                active=pending[begin:begin+environment_batch_size]
                with get_startup_timing().phase('planning.optimizer_batch',phase=f.phase,environments=len(active),iterations=iterations,recovery=recovery):
                    p,q,length,candidate_mask,cost,detail=optimize_joint(f,active,iterations=iterations,recovery=recovery)
                report['optimizer_batches'].append(detail)
                attempts[active]+=1
                if iterations==0:
                    candidate_mask&=(cost.masked_fill(~candidate_mask,float('inf')).amin(1)<=1e-6)[:,None]
                limit=min(7,p.shape[1])
                if f.phase=='approach' and f.task is not None and 'gaze_target_world' in f.task:
                    from .approach_gaze import candidate_scores
                    owners=active.repeat_interleave(limit)
                    scores=candidate_scores(f,owners,dict(
                        poses=p[:,:limit].flatten(0,1),commands=q[:,:limit].flatten(0,1),
                        length=length[:,:limit].flatten())).reshape(len(active),limit)
                    scores=scores.masked_fill(~candidate_mask[:,:limit],float('inf'))
                    order=torch.arange(p.shape[1],device=device)[None].expand(len(active),-1).clone()
                    order[:,:limit]=scores.argsort(dim=1,stable=True)
                    p=p.gather(1,order[:,:,None,None].expand_as(p))
                    q=q.gather(1,order[:,:,None,None].expand_as(q))
                    length=length.gather(1,order);candidate_mask=candidate_mask.gather(1,order)
                # Rank the SAME seven witnesses by the existing soft objective,
                # then stop certifying a row after a safe route has been found.
                # Each checked route still receives the full original sweep.
                for first,last in ((0,1),(1,3),(3,limit)):
                    last=min(last,limit)
                    if first>=last:continue
                    local,hyp=torch.where(candidate_mask[:,first:last]&~valid[active,None])
                    hyp+=first
                    safe_length=length[local,hyp]+(64 if f.phase=='traversal' else 0)<=f.capacity
                    local,hyp=local[safe_length],hyp[safe_length]
                    if not len(local):continue
                    owners=active[local]
                    with get_startup_timing().phase('planning.certificate_batch',phase=f.phase,hypotheses=len(owners)):
                        accepted,certificate,output=certify(f,p[local,hyp],q[local,hyp],length[local,hyp],owners)
                    if 'arm_endpoint_valid' in certificate:
                        report['arm_endpoint_rejections'].scatter_add_(0,owners,(~certificate['arm_endpoint_valid']).long())
                    if 'waypoint_screen_valid' in certificate:
                        report['waypoint_rejections'].scatter_add_(0,owners,(~certificate['waypoint_screen_valid']).long())
                    body=next((stage['valid']for stage in certificate['stages'] if stage['stage']=='body'),torch.zeros_like(accepted))
                    body_found=torch.zeros(e,device=device,dtype=torch.long)
                    body_found.scatter_reduce_(0,owners,body.long(),reduce='amax')
                    report['body_route_available']|=body_found.bool()
                    checks.scatter_add_(0,owners,(~accepted).long())
                    picked=torch.full((e,),len(owners),device=device,dtype=torch.long)
                    cert_indices=torch.arange(len(owners),device=device)
                    if f.phase=='approach' and f.task is not None and 'gaze_target_world' in f.task:
                        from gr00t.rl.auto_open.approach_gaze import select_certified_gaze
                        candidate_report = {}
                        accepted = select_certified_gaze(
                            f, owners, accepted, output, diagnostics=candidate_report)
                        candidate_report.update(
                            owners=owners.cpu().tolist(), candidate_indices=hyp.cpu().tolist(),
                            certificate=[dict(stage=c['stage'], valid=c['valid'].cpu().tolist(),
                                first_failed_sample=c['first_failed_sample'].cpu().tolist())
                                for c in certificate['stages']])
                        report.setdefault('gaze_candidates', []).append(candidate_report)
                    picked.scatter_reduce_(0,owners[accepted],cert_indices[accepted],reduce='amin')
                    selected=torch.where(picked<len(owners))[0];idx=picked[selected]
                    if not len(selected):continue
                    L=output['length'][idx];times=torch.arange(f.capacity,device=device)[None]
                    sample=times.expand(len(selected),-1).minimum(L[:,None]-1)
                    poses=output['poses'][idx[:,None],sample];raw=output['raw_commands'][idx[:,None],sample]
                    if f.phase=='traversal':
                        ee_positions[selected]=output['ee_positions'][idx[:,None],sample]
                        ee_orientations[selected]=output['ee_orientations'][idx[:,None],sample]
                        preset_start[selected]=output['preset_start_tick'][idx]
                    timeline.poses[selected]=poses;timeline.length[selected]=L
                    timeline.velocities[selected]=0.
                    delta=poses[:,1:]-poses[:,:-1];delta[...,2]=wrapped_angle(delta[...,2])
                    timeline.velocities[selected,:-1]=delta/float(f.env.dt)
                    timeline.first_segment_end[selected]=0;commands[selected]=raw
                    goal[selected]=poses[torch.arange(len(selected),device=device),L-1]
                    valid[selected]=True
    report['candidate_budget_exhausted']=~valid
    report['coupled_arm_route_valid']=valid.clone()
    synchronize(device)
    report['planning_and_verification_s']=time.perf_counter()-started
    return JointPlan(timeline,commands,valid,goal,report)


def trajectory_roots(roots, poses):
    """The same predicted moving body frame for FK and inverse certification."""
    from gr00t.rl.robot_control.motion_math import _quat_multiply, _yaw_quat
    result=roots[:,None].expand(-1,poses.shape[1],-1).clone()
    result[:,:,:2]=poses[:,:,:2]
    yaw=_yaw_from_wxyz(roots[:,3:7])
    result[:,:,3:7]=_quat_multiply(_yaw_quat(poses[:,:,2]-yaw[:,None]),roots[:,None,3:7])
    return result


@startup_phase('planning.ee_reference')
def ee_paths(roots, timeline, commands):
    """Convert certified joint realizations to the existing Cartesian interface."""
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    n = len(roots)
    rows = torch.arange(n,device=roots.device)
    length = timeline.length
    times = torch.arange(timeline.capacity,device=roots.device)
    body=trajectory_roots(roots,timeline.poses)
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    positions = roots.new_zeros(n,timeline.capacity,3)
    orientations = roots.new_zeros(n,timeline.capacity,4); orientations[:,:,0] = 1.
    owner,time = torch.where(times[None]<length[:,None])
    for begin in range(0,len(owner),4096):
        rr,tt = owner[begin:begin+4096],time[begin:begin+4096]
        root=body[rr,tt]
        p,r,_ = b2z1_gripper_pose_and_jacobian(root[:,:3].double(),root[:,[4,5,6,3]].double(),commands[rr,tt].double())
        positions[rr,tt] = p.to(roots)
        orientations[rr,tt] = _matrix_to_quaternion_wxyz(r).to(roots)
    active = times[None]<length[:,None]
    positions = torch.where(active[:,:,None],positions,positions[rows,length-1][:,None])
    orientations = torch.where(active[:,:,None],orientations,orientations[rows,length-1][:,None])
    return positions, orientations
