"""Bounded joint-mode arrival from an already joint-controlled panel station.

Only a failed original endpoint or arc/arrival search enables this fallback.
Targets and the base route stay fixed. Original hand meshes and all other robot colliders are
certified against the scene before joint commands may be installed.
"""
from copy import copy
import torch
from gr00t.rl.robot_control.precision import planning_precision
from gr00t.rl.robot_control.pose_planning import PLANNING_POSITION_TOLERANCE_M
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian, quaternion_xyzw_to_matrix
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


def recover_joint_goals(planner, fsm, state, rows, bank, original, *, force=False):
    from gr00t.rl.robot_control.pose_planning import solve_pose_targets
    from gr00t.rl.auto_open.panel_push_forecast import PANEL_PUSH_JOINT_MARGIN_RAD
    joint_mode = state.get('arm_joint_control_mask')
    empty = ~(original & bank['geometry_valid']).any(-1)
    if joint_mode is None:
        return original
    permitted=(torch.ones_like(empty) if force else empty) & joint_mode[rows]
    if hasattr(fsm,'panel_joint_arrival_visit'):
        permitted &= fsm.panel_joint_arrival_visit[rows] != fsm.stage_visit[rows,int(fsm.Stage.MOVE_TO_PANEL_STANDOFF)]
    pending = torch.where(permitted)[0]
    if not len(pending):
        return original
    # This caller-owned bank is also the output sink. The generic precision
    # decorator copies dictionaries, so normalize arithmetic explicitly here
    # rather than losing the recovered branch fields before arc planning.
    targets, quats = bank['targets'].double(), bank['quats'].double()
    goals = targets.new_zeros((*targets.shape[:2], 6))
    eligible = torch.zeros_like(original)
    owner, choice = torch.where(bank['geometry_valid'][pending])
    if not len(owner):
        return original
    owner = pending[owner]
    env_rows = rows[owner]
    limits = planner.joint_limits.to(targets)
    # This deterministic support is independent of scene seeds and does not
    # consume the actor's sampling RNG. No fixed alternative goal is inserted.
    support = torch.quasirandom.SobolEngine(6, scramble=False).draw(8).to(targets)
    support = torch.cat((support.new_full((1, 6), .5), .1+.8*support))
    guesses = limits[:, 0]+support*(limits[:, 1]-limits[:, 0])
    count, seeds = len(owner), len(guesses)
    repeat = lambda value: value[:, None].expand(-1, seeds, *value.shape[1:]).flatten(0, 1)
    roots = repeat(state['root_states'][env_rows].double())
    p, q = repeat(targets[owner, choice]), repeat(quats[owner, choice])
    result = solve_pose_targets(p, q, base_position_world=roots[:, :3],
        base_orientation_world_xyzw=roots[:, [4,5,6,3]],
        initial_arm_joint_positions=guesses[None].expand(count,-1,-1).flatten(0,1),
        joint_limits=limits)
    _, rotation, _ = b2z1_gripper_pose_and_jacobian(
        roots[:, :3], roots[:, [4,5,6,3]], result.arm_joint_positions)
    target_rotation = quaternion_xyzw_to_matrix(q[:, [1,2,3,0]])
    angle = torch.acos(((torch.einsum('nij,nij->n', rotation, target_rotation)-1)*.5).clamp(-1,1))
    margin = torch.minimum(result.arm_joint_positions-limits[:,0], limits[:,1]-result.arm_joint_positions).amin(-1)
    good = ((result.position_error.norm(dim=-1) <= PLANNING_POSITION_TOLERANCE_M) & (angle <= 2e-4)
            & (margin >= PANEL_PUSH_JOINT_MARGIN_RAD)).reshape(count, seeds)
    solutions = result.arm_joint_positions.reshape(count, seeds, 6)
    start = state['dof_pos'][env_rows][:, planner.arm_joint_ids].double()
    cost = (solutions-start[:,None]).abs().sum(-1).masked_fill(~good, torch.inf)
    selected = cost.argmin(-1)
    valid = good.any(-1)
    goals[owner, choice] = solutions[torch.arange(count, device=rows.device), selected]
    eligible[owner, choice] = valid
    bank['joint_arrival_goals'], bank['joint_arrival_mask'] = goals, eligible
    planner.path_diagnostics.append(('panel_joint_endpoint_search', rows.clone(), dict(
        original_empty=empty, forced_for_failed_arc=torch.full_like(empty,bool(force)),
        recovered_endpoints=eligible.sum(-1),
        solver_initializations=torch.full_like(rows, seeds))))
    return original | eligible


def _joint_references(start, goal, middle, capacity, speed, dt):
    """Direct and fold/turn/unfold routes, each bounded by deployed joint speed."""
    turn = middle.clone(); turn[:, 0] = goal[:, 0]
    vertices = torch.stack((torch.stack((start,goal,goal,goal),1),
                            torch.stack((start,middle,turn,goal),1)),1)
    return _references_from_vertices(vertices, capacity, speed, dt)


def _references_from_vertices(vertices, capacity, speed, dt):
    start=vertices[:,0,0]
    route_count=vertices.shape[1]
    delta = vertices[:,:,1:]-vertices[:,:,:-1]
    steps = torch.ceil((delta.abs()/speed[:,None,None]/dt).amax(-1)).long()
    ends = steps.cumsum(-1)
    lengths = ends[:,:,-1]+1
    tick = torch.arange(capacity, device=start.device)[None,None].expand(len(start),route_count,-1)
    clipped = torch.minimum(tick,(lengths-1)[:,:,None])
    segment = torch.searchsorted(ends.contiguous(),clipped.contiguous(),right=False).clamp_max(vertices.shape[2]-2)
    previous = torch.nn.functional.pad(ends[:,:,:-1],(1,0)).gather(2,segment)
    fraction = (clipped-previous).to(start.dtype)/steps.gather(2,segment).clamp_min(1)
    def gather(value, index):return value.gather(2,index[:,:,:,None].expand(-1,-1,-1,6))
    q0,q1=gather(vertices,segment),gather(vertices,segment+1)
    commands=q0+(q1-q0)*fraction[:,:,:,None]
    commands[:,:,0]=vertices[:,:,0]
    return commands.float(), lengths, vertices


@planning_precision
def certify_joint_arrivals(planner, fsm, state, rows, goals, *, approach_normal=None, waypoints=None):
    """Certify the exact two-limiter prediction, with <=5mm collider sweeps."""
    from gr00t.rl.auto_open.joint_arrival_scene import JointArrivalScene
    from gr00t.rl.auto_open.gripper_transit_geometry import GripperTransitGeometry
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    env = fsm.env
    model = env._shared_robot_collision_model
    capacity = fsm.panel_arrival_path.capacity
    limits = planner.joint_limits.to(goals)
    start = env.arm_joint_safety_targets[rows].float()
    speed = env.teleop_arm_joint_speed_limits.to(goals)[None].expand(len(rows),-1)*.9
    if waypoints is None:
        commands, lengths, vertices = _joint_references(start.double(),goals,
            fsm.middle_arm_joint_target[rows].double(),capacity,speed,float(fsm.dt))
    else:
        commands, lengths, vertices = _references_from_vertices(waypoints,capacity,speed,float(fsm.dt))
    route_count=commands.shape[1]
    owner = torch.arange(len(rows),device=rows.device).repeat_interleave(route_count)
    env_rows=rows[owner];desired=commands.flatten(0,1)
    length=lengths.flatten()
    valid=((vertices>=limits[:,0])&(vertices<=limits[:,1])).all((-1,-2)).flatten()
    valid &= length <= capacity-2
    limited=env.teleop_arm_joint_limited_targets[env_rows].float().clone()
    safety=env.arm_joint_safety_targets[env_rows].float().clone()
    produced=[]
    step=env.teleop_arm_joint_speed_limits.float()*float(fsm.dt)
    safety_step=float(env.arm_joint_target_speed_limit)*float(fsm.dt)
    for tick in range(capacity):
        limited=limited+(desired[:,tick]-limited).clamp(-step,step)
        safety=safety+(limited-safety).clamp(-safety_step,safety_step)
        produced.append(safety.clone())
    produced=torch.stack(produced,1).double()
    remaining=(produced-goals[owner,None]).abs().amax(-1)>1e-6
    last=(torch.arange(capacity,device=rows.device)[None]*remaining).amax(-1)+2
    length=torch.maximum(length,last)
    valid &= (length<=capacity-2) & ((produced[:,-1]-goals[owner]).abs().amax(-1)<1e-6)
    source=planner.retract_scene;source.update(state)
    scene=copy(source)
    if scene.room is not None:
        scene.room=copy(scene.room)
        scene.room.ground_z=env.get_invariant_goal_reference_origin()[:,2].double()
    all_scene=copy(scene);all_scene.moving_with_panel=torch.zeros_like(scene.moving_with_panel)
    static_scene=copy(scene)
    static_scene.box_groups=[g for g in scene.box_groups if not bool(scene.moving_with_panel[:,g[0]].all())]
    static_scene.mesh_groups=[g for g in scene.mesh_groups if not bool(scene.moving_with_panel[:,g[0]].all())]
    wall,all_obstacles=JointArrivalScene(scene),JointArrivalScene(all_scene)
    aperture=fsm.q_closed[env_rows,None]
    full_hand=GripperTransitGeometry(scene,env_rows,planner.joint_grasp_model,aperture)
    static_hand=GripperTransitGeometry(static_scene,env_rows,planner.joint_grasp_model,aperture)
    # Exact gripper meshes replace only jaw/TCP bounds; link06 arm stays arm.
    keep = ~model.gripper_parts
    actual=state['dof_pos'][env_rows][:,planner.arm_joint_ids].double()
    previous=env.arm_joint_safety_targets[env_rows].double()
    points=torch.cat((actual[:,None],previous[:,None],produced),1)
    delta=points[:,1:]-points[:,:-1]
    subdivisions=torch.ceil((delta.abs()*model.joint_motion_radii[planner.arm_joint_ids]).sum(-1)/.005).long().clamp_min(1)
    active=torch.arange(capacity+1,device=rows.device)[None] < length[:,None]+1
    local,segment=torch.where(active & valid[:,None])
    if len(local):
        count=subdivisions[local,segment]+1;ends=count.cumsum(0)
        flat=torch.arange(int(ends[-1]),device=rows.device)
        edge=torch.searchsorted(ends,flat,right=True)
        first=ends-count
        fraction=(flat-first[edge]).double()/subdivisions[local[edge],segment[edge]]
        signs=goals.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
        # These are continuations of the real joint-controlled start, including
        # the measured-to-command sweep. A strict first sample here bypassed
        # the shared contact-departure rule used by ordinary EE arrivals.
        sweep_lengths=torch.zeros_like(length)
        sweep_lengths.scatter_add_(0,local,count)
        offsets=sweep_lengths.cumsum(0)-sweep_lengths
        sweep_owner=local[edge]
        samples=flat-offsets[sweep_owner]
        clocks=goals.new_zeros((len(length),int(sweep_lengths.max())))
        clocks[sweep_owner,samples]=(segment[edge].to(goals)+fraction-1).clamp_min(0)*float(fsm.dt)
        def colliders(who,arm):
            joints=state['dof_pos'][env_rows[who]].double().clone()
            joints[:,planner.arm_joint_ids]=arm
            roots=state['root_states'][env_rows[who]].double()
            center,axes=model.local_boxes(joints)
            corners=center[:,:,None]+torch.einsum('nbij,bkj->nbki',axes,signs[None]*model.half[:,None])
            corners=_quat_rotate(roots[:,None,None,3:7],corners)+roots[:,None,None,:3]
            p,rotation,_=b2z1_gripper_pose_and_jacobian(roots[:,:3],roots[:,[4,5,6,3]],arm)
            q=_matrix_to_quaternion_wxyz(rotation)
            return corners[:,keep],full_hand.world_corners(p,q,aperture[who,0])
        initial_arm,initial_hand=colliders(torch.arange(len(length),device=rows.device),actual)
        gates=((wall,goals.new_tensor([.0525,.0525,.0275]),initial_arm),
               (all_obstacles,goals.new_tensor([.0055,.0055,.0055]),initial_arm),
               (full_hand.scene,.0085,initial_hand),
               (static_hand.scene,.0525,initial_hand))
        histories=[SceneContactDeparture(scene,env_rows,corners,margin,clocks.shape[1],
                       part_bodies=(model.body_indices[keep] if i<2 and hasattr(model,"body_indices") else None))
                   for i,(scene,margin,corners) in enumerate(gates)]
        for begin in range(0,len(flat),64):
            part=edge[begin:begin+64]
            surviving=valid[local[part]]
            if not bool(surviving.any()):
                continue
            alpha=fraction[begin:begin+64][surviving]
            part=part[surviving];who,tick=local[part],segment[part]
            arm=points[who,tick]+alpha[:,None]*delta[who,tick]
            arm_corners,hand_corners=colliders(who,arm)
            sample=samples[begin:begin+64][surviving]
            clear=torch.ones(len(who),device=rows.device,dtype=torch.bool)
            for i,(history,(_,margin,_)) in enumerate(zip(histories,gates)):
                clear &= history.observe(who,sample,arm_corners if i<2 else hand_corners,
                                         margin,float(fsm.dt),sample_times_s=clocks[who,sample])
            bad=torch.zeros_like(valid,dtype=torch.long)
            bad.scatter_reduce_(0,who,(~clear).long(),reduce='amax')
            valid &= bad==0
        for history in histories:
            valid &= history.finish(sweep_lengths,float(fsm.dt),sample_times_s=clocks)
    root=state['root_states'][env_rows].double()[:,None].expand(-1,capacity,-1)
    p,rotation,_=b2z1_gripper_pose_and_jacobian(root[:,:,:3].reshape(-1,3),
        root[:,:,[4,5,6,3]].reshape(-1,4),produced.reshape(-1,6))
    p=p.reshape(len(env_rows),capacity,3);q=_matrix_to_quaternion_wxyz(rotation).reshape(len(env_rows),capacity,4)
    cost=(desired[:,1:]-desired[:,:-1]).abs().amax(-1).sum(-1).reshape(len(rows),route_count)
    safe=valid.reshape(len(rows),route_count);choice=cost.masked_fill(~safe,torch.inf).argmin(-1)
    selected=torch.arange(len(rows),device=rows.device)*route_count+choice
    output=(desired[selected],p[selected],q[selected],length[selected].clamp(1,capacity),safe.any(-1),choice)
    if waypoints is None and approach_normal is not None:
        pending=torch.where(~output[4])[0]
        if len(pending):
            vertices=precontact_joint_vertices(planner,fsm,state,rows[pending],goals[pending],approach_normal[pending])
            extra=certify_joint_arrivals(planner,fsm,state,rows[pending],goals[pending],waypoints=vertices)
            recovered=pending[extra[4]]
            if len(recovered):
                for destination,value in zip(output,extra):destination[recovered]=value[extra[4]]
    return output


def select_joint_arrivals(planner,fsm,state,rows,bank,valid,lengths,angles,candidate_valid,preferred):
    from gr00t.rl.auto_open.panel_push_forecast import select_panel_arc
    import math
    n=len(rows);device=rows.device
    accepted=torch.zeros(n,device=device,dtype=torch.bool);chosen=torch.zeros(n,device=device,dtype=torch.long)
    stop=angles.new_zeros(n);complete=torch.zeros_like(accepted);attempts=torch.zeros(n,device=device,dtype=torch.long)
    available=bank.get('joint_arrival_mask',torch.zeros_like(candidate_valid)) & candidate_valid
    for _ in range(8):
        pending=torch.where(~accepted & available.any(-1))[0]
        if not len(pending):break
        priority=available[pending]&preferred[pending]
        priority=torch.where(priority.any(-1)[:,None],priority,available[pending])
        selected,eligible,ends,done=select_panel_arc(valid[pending],lengths[pending],angles[pending],
            priority,minimum_progress_rad=math.radians(5.)if fsm.pull_door else 0.,
            prefer_longest=bank.get("prefer_longest", False))
        available[pending[~eligible]]=False
        rr=pending[eligible]
        if not len(rr):continue
        cc=selected[eligible];available[rr,cc]=False;attempts[rr]+=1
        normal=bank['targets'][rr,cc]+bank['tip_offset'][rr,cc]-bank['tip_surface'][rr,cc]
        normal=normal/normal.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        commands,p,q,count,safe,route=certify_joint_arrivals(planner,fsm,state,rows[rr],bank['joint_arrival_goals'][rr,cc],approach_normal=normal)
        dest=rr[safe]
        if len(dest):
            fsm.panel_arrival_path.install_tensor(rows[dest],p[safe],q[safe],count[safe])
            fsm.panel_arrival_joint_commands[rows[dest]]=commands[safe]
            fsm.panel_joint_arrival_valid[rows[dest]]=True
            fsm.panel_joint_arrival_settle[rows[dest]]=0
            fsm.panel_joint_arrival_goal[rows[dest]]=bank['joint_arrival_goals'][dest,cc[safe]].float()
            if hasattr(fsm,'panel_joint_arrival_budget'):
                fsm.panel_joint_arrival_budget[rows[dest]]=count[safe].to(torch.int32)+10
            if hasattr(fsm,'panel_joint_arrival_visit'):
                fsm.panel_joint_arrival_visit[rows[dest]]=fsm.stage_visit[rows[dest],int(fsm.Stage.MOVE_TO_PANEL_STANDOFF)]
            accepted[dest]=True;chosen[dest]=cc[safe];stop[dest]=ends[eligible][safe];complete[dest]=done[eligible][safe]
        planner.path_diagnostics.append(('panel_joint_arrival_certificate',rows[rr].clone(),dict(
            accepted=safe,length=count,selected_route=route,target_joints_rad=bank['joint_arrival_goals'][rr,cc])))
    return chosen,accepted,stop,complete,attempts


def precontact_joint_vertices(planner,fsm,state,rows,goals,normal):
    """Small door-relative support; each complete route is certified by caller."""
    from gr00t.rl.robot_control.pose_planning import solve_pose_targets
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
    root=state['root_states'][rows].double()
    position,rotation,_=b2z1_gripper_pose_and_jacobian(root[:,:3],root[:,[4,5,6,3]],goals)
    tangent=torch.stack((-normal[:,1],normal[:,0],normal[:,2]*0),-1)
    offsets=torch.stack((.1*normal-.15*tangent,.1*normal+.15*tangent,.15*normal),1)
    n,k=len(rows),offsets.shape[1]
    repeat=lambda x:x[:,None].expand(-1,k,*x.shape[1:]).flatten(0,1)
    limits=planner.joint_limits.to(goals)
    result=solve_pose_targets((position[:,None]+offsets).flatten(0,1),repeat(_matrix_to_quaternion_wxyz(rotation)),
        base_position_world=repeat(root[:,:3]),base_orientation_world_xyzw=repeat(root[:,[4,5,6,3]]),
        initial_arm_joint_positions=repeat(goals),joint_limits=limits)
    pre=result.arm_joint_positions.reshape(n,k,6)
    _,achieved,_=b2z1_gripper_pose_and_jacobian(repeat(root[:,:3]),repeat(root[:,[4,5,6,3]]),result.arm_joint_positions)
    angle=torch.acos(((torch.einsum('nij,nij->n',achieved,repeat(rotation))-1)*.5).clamp(-1,1))
    good=((result.position_error.norm(dim=-1)<=PLANNING_POSITION_TOLERANCE_M)&(angle<=2e-4)).reshape(n,k)
    support=torch.quasirandom.SobolEngine(3,scramble=False).draw(8).to(goals)
    fold=state['dof_pos'][rows][:,planner.arm_joint_ids].double()[:,None].expand(-1,8,-1).clone()
    fold[:,:,1:4]=limits[None,None,1:4,0]+(.05+.9*support)[None]*(limits[None,None,1:4,1]-limits[None,None,1:4,0])
    fold=fold[:,:,None].expand(-1,-1,k,-1).reshape(n,8*k,6)
    pre=pre[:,None].expand(-1,8,-1,-1).reshape(n,8*k,6)
    turn=fold.clone();turn[:,:,0]=pre[:,:,0]
    start=fsm.env.arm_joint_safety_targets[rows].double()[:,None].expand_as(fold)
    end=goals[:,None].expand_as(fold)
    vertices=torch.stack((start,fold,turn,pre,end),2)
    # Invalid IK supports fail the existing joint-limit certificate without
    # entering any collision query; the actual endpoint stays unchanged.
    vertices[:,:,3,0]=torch.where(good[:,None].expand(-1,8,-1).reshape(n,8*k),vertices[:,:,3,0],limits[0,1]+1.)
    return vertices
