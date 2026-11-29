"""Collision-free horizontal insertion goals and the shared passive EE roadmap.

Targets retain the canonical horizontal zero-flip pose. Transit nodes may tilt;
a bounded full-attitude roadmap connects the measured hand to the fixed goal.
"""
import math
import torch

from gr00t.rl.auto_open.first_pull_entry import insertion_endpoint_radius
from gr00t.rl.robot_control.insertion_math import quat_rotate, _yaw_rotate
from gr00t.rl.auto_open.gripper_route_geometry import GripperRouteGeometry
from gr00t.rl.robot_control.precision import planning_precision, published_tensor

YAW_OFFSETS_DEG = (0., 30., -30., 60., -60., 90., -90., 120., -120., 150., -150., 180.)
ROUTE_GOALS_PER_RETRY = 8
MAX_ROUTE_QUERY_BATCH = 128


def horizontal_orientation(yaw, roll_sign, depth_local=None):
    c, s = torch.cos(yaw/2), torch.sin(yaw/2)
    h = math.sqrt(.5)
    q = torch.stack((c*h, roll_sign*c*h, roll_sign*s*h, s*h), -1)
    if depth_local is not None:
        from gr00t.rl.robot_control.insertion_math import _matrix_quat
        from legged_gym.utils.ee_steady_inverse_gpu import _quaternion_multiply_wxyz
        depth = depth_local/depth_local.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        up = depth.new_tensor([0.,1.,0.]).expand_as(depth)
        up = up-depth*(up*depth).sum(-1,keepdim=True)
        up = up/up.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        basis = torch.stack((depth,up,torch.cross(depth,up,dim=-1)),-1)
        align = _matrix_quat(basis.transpose(-1,-2))
        q = _quaternion_multiply_wxyz(q,align)
    return q


def unflipped_horizontal_orientation(yaw, depth_local=None):
    """Middle-preset jaw handedness, shared online/offline, zero extra flip.

    The gripper-link frame has an authored -90deg stator roll. Its local +Z
    closing direction points LEFT of the forward axis in the middle preset.
    The previous +90deg branch reversed fixed/moving fingers (180deg extra
    roll), although both branches looked horizontal in a top view.
    """
    return horizontal_orientation(yaw, -torch.ones_like(yaw), depth_local)


def closed_geometry(cache, state, rows, scene):
    """Bound every authored closed hand/wrist convex part in its EE frame."""
    parts = [cache._local(part, state, rows).double() for part in cache.parts]
    low = torch.stack([p.amin(1) for p in parts], 1)
    high = torch.stack([p.amax(1) for p in parts], 1)
    axes = torch.eye(3, device=low.device, dtype=low.dtype)[None, None].expand(len(rows),len(parts),-1,-1)
    from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts,OriginalMeshScene
    if not hasattr(cache,'_original_mesh_spec'):
        cache._original_mesh_spec=ConvexParts(parts)
    spec=cache._original_mesh_spec
    coefficients=spec.coefficients_for_parts(parts)
    source=None if scene is None else OriginalMeshScene(scene,spec,coefficients,rows)
    geometry = GripperRouteGeometry(source, rows, (low+high)/2, axes, (high-low)/2)
    geometry.original_parts=tuple(parts)
    geometry.mesh_spec=spec
    geometry.mesh_coefficients=coefficients
    fingers = torch.cat([cache._local(cache.clouds[k], state, rows).double()
                         for k in ('fixed_finger','moving_finger')], 1)
    # A fixed material vertex is retained when yaw changes later.
    fixed = cache._local(cache.clouds['fixed_finger'],state,rows).double()
    moving = cache._local(cache.clouds['moving_finger'],state,rows).double()
    side = moving.mean(1)-fixed.mean(1)
    side = side/side.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    depth = side.new_tensor([1.,0.,0.]).expand_as(side).clone()
    depth -= side*(depth*side).sum(-1,keepdim=True)
    geometry.depth_local = depth/depth.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    distal = (fingers*geometry.depth_local[:,None]).sum(-1).argmax(1)
    tip = fingers.gather(1,distal[:,None,None].expand(-1,1,3))[:,0]
    return geometry, tip


@planning_precision
def insertion_targets(cache, state, rows, samples, tip_local, geometry, *,
                      frame_edge_m, hardware_height_bounds, config, goal_reference=None):
    """Generate full-circle horizontal endpoint proposals; no transit assumption."""
    n, count = samples['height_m'].shape
    angle = cache.hinge_axis_sign[rows]*state['door_joint_position'][rows,cache.hinge_idx[rows]]
    tangent = cache.tangent[rows]
    outward = frame_edge_m[:,None]*tangent + cache.panel_width[rows,None]*_yaw_rotate(angle,tangent)
    outward[:,2] = 0
    outward = outward/outward.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    depth_local = getattr(geometry,'depth_local',outward.new_tensor([1.,0.,0.]).expand(n,-1))
    direction = quat_rotate(state['ee_orn'][rows],depth_local)
    base_yaw = torch.atan2(direction[:,1],direction[:,0])
    full_circle = base_yaw[:,None]+torch.deg2rad(base_yaw.new_tensor(YAW_OFFSETS_DEG))[None]
    gap_yaw = torch.atan2(-outward[:,1],-outward[:,0])
    capture = gap_yaw[:,None]+torch.deg2rad(base_yaw.new_tensor([0.,5.,-5.,10.,-10.,20.,-20.,30.,-30.]))[None]
    bias = torch.atan2(depth_local[:,2],depth_local[:,0])
    depth_axis_heading = gap_yaw[:,None]+torch.stack((bias,-bias),-1)
    yaw = torch.cat((depth_axis_heading,capture,full_circle),-1)
    # Keep the canonical, unflipped jaw orientation only (flip offset 0deg).
    # Do not add a 180deg alternative or select a branch from the current pose.
    qs = unflipped_horizontal_orientation(yaw, depth_local[:,None])
    width = qs.shape[1]
    q = qs[:,None].expand(-1,count,-1,-1).reshape(n,count*width,4)
    height = samples['height_m'][:,:,None].expand(-1,-1,width).flatten(1)
    insertion = samples['insertion_m'][:,:,None].expand(-1,-1,width).flatten(1)
    anchor = cache.hinge_world[rows,None]+(cache.panel_width[rows,None]-insertion)[...,None]*outward[:,None]
    anchor[...,2] = height
    offset = quat_rotate(q,tip_local[:,None])
    end = anchor-offset
    # Preserve the existing height_m contract: it is the EE world height.
    # The actual material-tip height follows from the orientation-dependent
    # offset, rather than silently moving the EE by that offset in Z.
    end[...,2] = height
    # Retain both a centered material tip and a centered EE shaft. The latter
    # lets the real asymmetric tip occupy another free point of the wedge;
    # it does not force that material vertex onto the angle bisector.
    radial = cache.panel_width[rows,None]-insertion-(offset*outward[:,None]).sum(-1)
    shaft_end = cache.hinge_world[rows,None]+radial[...,None]*outward[:,None]
    shaft_end[...,2] = height
    end = torch.stack((shaft_end,end),2).flatten(1,2)
    q = q[:,:,None].expand(-1,-1,2,-1).flatten(1,2)
    offset = offset[:,:,None].expand(-1,-1,2,-1).flatten(1,2)
    anchor = end+offset
    relative = anchor-cache.hinge_world[rows,None]
    cross = tangent[:,None,0]*relative[...,1]-tangent[:,None,1]*relative[...,0]
    dot = (tangent[:,None]*relative).sum(-1)
    tip_angle = torch.atan2(cross,dot)
    wedge_safe = (tip_angle>=torch.minimum(angle,angle*0)[:,None]) & (tip_angle<=torch.maximum(angle,angle*0)[:,None])
    # Heights are evaluated on the actual closed-part bounds, not a fixed 42mm half-height.
    center = quat_rotate(q[:,:,None],geometry.centers[:,None]) + end[:,:,None]
    axes = quat_rotate(q[:,:,None,None],geometry.axes[:,None])
    extent_z = (axes[...,2].abs()*geometry.halves[:,None]).sum(-1)
    zlow,zhi = (center[...,2]-extent_z).amin(-1),(center[...,2]+extent_z).amax(-1)
    bounds = hardware_height_bounds
    hardware = ~((zlow < bounds[:,1,None]+config.hardware_clearance_m)&
                 (zhi > bounds[:,0,None]-config.hardware_clearance_m))
    radius = insertion_endpoint_radius(end,state['root_states'][rows],goal_reference)
    valid = hardware & wedge_safe & (angle.abs()[:,None]>1e-6) & torch.isfinite(end).all(-1)
    valid &= radius <= config.insertion_max_horizontal_radius_m
    geometry_check_counts = {
        'total_candidates': torch.full_like(rows, valid.shape[-1]),
        'hardware_height_clear': hardware.sum(-1),
        'tip_inside_wedge': wedge_safe.sum(-1),
        'nonzero_door_angle': (angle.abs()[:,None]>1e-6).expand_as(valid).sum(-1),
        'finite_endpoint': torch.isfinite(end).all(-1).sum(-1),
        'horizontal_radius_clear': (radius <= config.insertion_max_horizontal_radius_m).sum(-1),
        'obstacle_query_candidates': valid.sum(-1),
    }
    owner, column = torch.where(valid)
    signs = end.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
    for begin in range(0,len(owner),512):
        oi,ci = owner[begin:begin+512],column[begin:begin+512]
        corners = center[oi,ci,:,None]+torch.einsum('njac,njka->njkc',axes[oi,ci],
            signs[None,None]*geometry.halves[oi,:,None])
        valid[oi,ci] &= geometry.obstacles.clear(geometry.rows[oi],corners,end.new_full((3,),.003)).all(-1)
    return dict(endpoint=end,orientation=q,contact_point=anchor,tip_local=tip_local,
                feasible=valid,height_bounds=torch.stack((zlow,zhi),-1),
                endpoint_horizontal_radius_m=radius,
                geometry_check_counts=geometry_check_counts)


def insertion_nodes(state,end,end_q,limits, *, expanded=False):
    """Full FK attitudes plus short, fixed-goal approach proposals.

    Intermediate tilt is allowed; every pose/edge still passes unchanged IK,
    collision and timing gates. The horizontal zero-flip endpoint is untouched.
    """
    from gr00t.rl.robot_control.ee_pose_nodes import sample_pose_nodes
    p,q = sample_pose_nodes(state,end,end_q,limits)
    if expanded:
        midpoint = dict(state)
        midpoint['arm_joint_positions'] = (limits[:,0]+limits[:,1])[None]/2
        midpoint['arm_joint_positions'] = midpoint['arm_joint_positions'].expand(len(end),-1)
        extra_p,extra_q = sample_pose_nodes(midpoint,end,end_q,limits)
        # Independent FK coverage, without doubling the original node bank.
        p = torch.cat((p,extra_p[:,32:96]),1)
        q = torch.cat((q,extra_q[:,32:96]),1)
    coordinates = torch.cartesian_prod(end.new_tensor([-.10,-.05,-.02,0.]),
        end.new_tensor([-.10,-.05,0.,.05,.10]), end.new_tensor([-.05,0.,.05]))
    n,t = state['panel_normal'],state['panel_tangent']
    offset = coordinates[None,:,:1]*n[:,None]+coordinates[None,:,1:2]*t[:,None]
    offset[:,:,2] += coordinates[None,:,2]
    return (torch.cat((p,end[:,None]+offset),1),
            torch.cat((q,end_q[:,None].expand(-1,len(coordinates),-1)),1))


def plan_insertion_route(local,end,end_q,limits,geometry,dt):
    """Small first search; add coverage/work only for still-disconnected goals."""
    from gr00t.rl.robot_control.ee_planning import plan_ee_path
    result = plan_ee_path(local,end,end_q,limits,geometry,geometry,clearance_m=.003,
        node_sampler=insertion_nodes,node_refiner=None,dt=dt,
        edge_budget=384,neighbors=16,max_pose_nodes=192)
    p,q,lengths,found = result
    retry = torch.where(~found)[0]
    if len(retry):
        state = {k:v[retry] for k,v in local.items()}
        g = geometry.select(retry)
        def expanded_nodes(*args):return insertion_nodes(*args,expanded=True)
        pp,qq,ll,ok = plan_ee_path(state,end[retry],end_q[retry],limits,g,g,
            clearance_m=.003,node_sampler=expanded_nodes,node_refiner=None,dt=dt,
            edge_budget=768,neighbors=24,max_pose_nodes=256)
        p[retry],q[retry],lengths[retry],found[retry] = pp,qq,ll,ok
    return p,q,lengths,found



def preserve_insertion_goal(positions, orientations, lengths, end, end_q, overflow):
    """Certify published commands after interpolation and retiming.

    Interior samples, endpoints and padding use the same float32 coordinates
    installed by PaddedPathBank. An overflowing path remains rejected and is
    never made complete by replacing its truncated final reference.
    """
    positions, orientations = published_tensor(positions), published_tensor(orientations)
    end, end_q = published_tensor(end), published_tensor(end_q)
    after = torch.arange(positions.shape[1],device=positions.device)[None]>=lengths[:,None]-1
    after &= ~overflow[:,None]
    return (torch.where(after[...,None],end[:,None],positions),
            torch.where(after[...,None],end_q[:,None],orientations))


def unique_insertion_goals(positions, orientations, eligible):
    """Keep the first exactly identical request per stance, without rounding.

    Different stances retain separate requests. Nearby positions or different
    orientations are never merged, and the original candidate order survives.
    """
    owner,column=torch.where(eligible)
    result=torch.zeros_like(eligible)
    if not len(owner):return result
    request=torch.cat((owner[:,None].to(positions),positions[owner,column],orientations[owner,column]),-1)
    _,inverse=torch.unique(request,dim=0,return_inverse=True)
    index=torch.arange(len(owner),device=owner.device)
    first=torch.full((len(owner),),len(owner),device=owner.device,dtype=torch.long)
    first.scatter_reduce_(0,inverse,index,reduce='amin')
    keep=index==first[inverse]
    result[owner[keep],column[keep]]=True
    return result


def _next_route_goal_batch(pending,chosen,attempts,targets,goal_joints,goal_acceptor,diagnostics):
    """Try one first goal; coalesce bounded alternatives only after route failure.

    Continuations still receive one hypothesis per environment, since their
    predicted articulation state is owned by that environment. Passive route
    requests may repeat an owner without mutating its state.
    """
    budget=torch.where(attempts>0,ROUTE_GOALS_PER_RETRY,1)
    tested=torch.zeros_like(attempts)
    owners,columns=[],[]
    queued=0
    for _ in range(ROUTE_GOALS_PER_RETRY):
        active=torch.where((chosen<0)&pending.any(-1)&(tested<budget))[0]
        active=active[:MAX_ROUTE_QUERY_BATCH-queued]
        if not len(active):break
        column=pending[active].long().argmax(-1)
        pending[active,column]=False
        tested[active]+=1
        if goal_acceptor is not None:
            count=len(active)
            diagnostics['goal_followup_attempts'][active]+=1
            continued=goal_acceptor(active,targets['endpoint'][active,column],
                targets['orientation'][active,column],goal_joints[active,column])
            diagnostics['continuation_rejected'][active]+=(~continued).long()
            active,column=active[continued],column[continued]
            from gr00t.rl.data_collection.progress import completed_planning_work
            completed_planning_work('insertion_continuation_candidates',count)
        if len(active):
            owners.append(active);columns.append(column);queued+=len(active)
    empty=torch.empty(0,device=pending.device,dtype=torch.long)
    return (torch.cat(owners),torch.cat(columns)) if owners else (empty,empty)


@planning_precision
def certify_insertion_route(p,q,ll,overflow,end,end_q,geometry,scene,wall,state,rows,
                            joint_ids,limits,config,dt,cache,frame_edge_m,wall_front_m):
    """One unchanged dense IK/timing/mesh/full-arm certificate for a proposal."""
    from gr00t.rl.robot_control.pose_planning import solve_pose_targets
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture, packed_prefix_allowance, contact_departure
    from gr00t.rl.auto_open.first_pull_wall import first_pull_path_steps, retime_first_pull_paths
    capacity = p.shape[1]
    p,q = preserve_insertion_goal(p,q,ll,end,end_q,overflow)
    local_owner,sample = torch.where(torch.arange(capacity,device=rows.device)[None]<ll[:,None])
    ar = rows[local_owner];root = state['root_states'][ar]
    inverse = solve_pose_targets(p[local_owner,sample],q[local_owner,sample],
        base_position_world=root[:,:3],base_orientation_world_xyzw=root[:,[4,5,6,3]],
        initial_arm_joint_positions=state['dof_pos'][ar][:,joint_ids],joint_limits=limits)
    joints = p.new_zeros((*p.shape[:2],6));joints[local_owner,sample] = inverse.arm_joint_positions
    pe = inverse.position_error.norm(dim=-1);qe=2*torch.asin(inverse.orientation_error.norm(dim=-1).clamp(0,1))
    bad = ((pe-packed_prefix_allowance(pe,config.position_tolerance_m,p,q,local_owner,sample)>config.position_tolerance_m)|
           (qe-packed_prefix_allowance(qe,math.radians(1),p,q,local_owner,sample)>math.radians(1)))
    valid = ~overflow & (p.new_zeros(len(rows)).scatter_reduce_(0,local_owner,bad.to(p),reduce='amax')==0)
    steps = first_pull_path_steps(p,q,joints,ll)
    pp,qq,nn,timed_overflow = retime_first_pull_paths(p,q,joints,ll)
    pp,qq = preserve_insertion_goal(pp,qq,nn,end,end_q,overflow|timed_overflow)
    capacity_rejected = overflow | timed_overflow
    residual_rejected = ~valid & ~overflow
    valid &= ~timed_overflow
    # This is the final timed path certification, not a new history at every edge.
    timed = geometry
    own,ss = torch.where(torch.arange(capacity,device=rows.device)[None]<nn[:,None])
    # Build OBB corners with extents applied in their local axes.
    signs = pp.new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
    local_corners = timed.centers[:,:,None]+torch.einsum('njac,njka->njkc',timed.axes,signs[None,None]*timed.halves[:,:,None])
    corners = pp[own,ss,None,None]+quat_rotate(qq[own,ss,None,None],local_corners[own])
    # Contact history and its first issued sample must share one origin.
    # Joint-to-EE fallback has already been applied by ee_command_start.
    initial = pp[:,0,None,None]+quat_rotate(qq[:,0,None,None],local_corners)
    departure = SceneContactDeparture(scene,rows,initial,pp.new_full((3,),.003),capacity)
    departure.observe(own,ss,corners,pp.new_full((3,),.003),dt)
    collision_ok = departure.finish(nn,dt)
    collision_rejected = ~collision_ok
    valid &= collision_ok
    # Same 10mm margin and timed initial departure; actual finite frames and
    # separate convex/capsule parts replace the conservative halfspaces.
    if hasattr(wall,'finite_clearance'):
        gap = wall.finite_clearance(root,inverse.arm_joint_positions,
            state['gripper_position'][ar,0],scene,ar)
    else:
        gap = wall.clearance(root,inverse.arm_joint_positions,state['gripper_position'][ar,0],
            cache.hinge_world[ar],cache.door_normal[ar],cache.tangent[ar],
            frame_edge_m[local_owner],wall_front_m[local_owner])
    dense = p.new_zeros(p.shape[:2]);mask = torch.zeros_like(dense,dtype=torch.bool)
    dense[local_owner,sample]=gap-.01;mask[local_owner,sample]=True
    clock=torch.cat((steps.new_zeros(len(steps),1),steps.cumsum(-1)),1)*dt
    wall_ok = contact_departure(dense,mask,dt,sample_times_s=clock,endpoint_clearance_m=0.)
    wall_rejected = ~wall_ok
    valid &= wall_ok
    return dict(positions=pp,orientations=qq,lengths=nn,valid=valid,
        capacity_rejected=capacity_rejected,residual_rejected=residual_rejected,
        collision_rejected=collision_rejected,wall_rejected=wall_rejected,
        pretime_positions=p,pretime_orientations=q,pretime_lengths=ll)


def repair_insertion_wall_clearance(certificate, outward_normal, recertify):
    """Try four existing outward proposals after a scene or wall veto.

    Start/end and attitudes stay fixed. Every proposal passes the same full
    dense certificate, including publication, IK, original meshes and the
    existing 10mm arm/frame requirement. Common successful routes do no work.
    """
    valid=certificate['valid']
    eligible=(~valid & (certificate['wall_rejected'] | certificate['collision_rejected'])
              & ~certificate['capacity_rejected'] & ~certificate['residual_rejected'])
    attempts=torch.zeros_like(valid,dtype=torch.long)
    success=torch.zeros_like(valid)
    if not eligible.any():return attempts,success
    source=certificate['pretime_positions']
    orientation=certificate['pretime_orientations']
    length=certificate['pretime_lengths']
    sample=torch.arange(source.shape[1],device=source.device)[None]
    fraction=sample.to(source)/(length[:,None]-1).clamp_min(1)
    bump=torch.where((sample>0)&(sample<length[:,None]-1),
        torch.sin(torch.pi*fraction.clamp(0,1)).square(),0.)
    for distance in (.006,.012,.024,.048):
        rows=torch.where(eligible & ~valid)[0]
        if not len(rows):break
        proposed=source[rows]+distance*bump[rows,:,None]*outward_normal[rows,None].to(source)
        proposed=published_tensor(proposed)
        trial=recertify(rows,proposed,orientation[rows])
        attempts[rows]+=1
        accepted=trial['valid'];passed=rows[accepted]
        for key in ('positions','orientations','lengths'):
            certificate[key][passed]=trial[key][accepted]
        valid[passed]=True;success[passed]=True
    return attempts,success


@planning_precision
def plan_insertion(cache,state,rows,samples,scene,joint_ids,limits,*,frame_edge_m,
                   wall_front_m,hardware_height_bounds,config,goal_reference,dt,
                   goal_acceptor=None,wall_checker=None,contact_panel=False,precomputed_targets=None,panel_index=None):
    from gr00t.rl.robot_control.pose_planning import solve_pose_targets
    from gr00t.rl.auto_open.first_pull_wall import FirstPullArmWallGPU
    cad_scene=scene
    geometry,tip = closed_geometry(cache,state,rows,scene)
    scene=geometry.obstacles
    if panel_index is not None:
        from gr00t.rl.auto_open.gap_contact_scene import GapContactScene, GapContactRouteGeometry
        scene = GapContactScene(scene,cache.hinge_world,panel_index)
        contact_geometry = GapContactRouteGeometry(scene,rows,geometry.centers,geometry.axes,geometry.halves)
        contact_geometry.original_parts=geometry.original_parts
        contact_geometry.mesh_spec=geometry.mesh_spec
        contact_geometry.mesh_coefficients=geometry.mesh_coefficients
        contact_geometry.depth_local = geometry.depth_local
        geometry = contact_geometry
    if precomputed_targets is not None:
        targets = precomputed_targets
    elif contact_panel:
        width = len(YAW_OFFSETS_DEG)
        proposals = {key:value[:,:,None].expand(-1,-1,width).flatten(1)
                     for key,value in samples.items()}
        proposals['yaw_offset_rad'] = torch.deg2rad(
            samples['height_m'].new_tensor(YAW_OFFSETS_DEG))[None,None].expand(
                len(rows),samples['height_m'].shape[1],-1).flatten(1)
        targets = cache.plan(state,rows,proposals,frame_edge_m=frame_edge_m,
            wall_front_m=wall_front_m,hardware_height_bounds=hardware_height_bounds,targets_only=True)
        radius = insertion_endpoint_radius(targets['endpoint'],state['root_states'][rows],goal_reference)
        targets['feasible'] &= radius <= config.insertion_max_horizontal_radius_m
    else:
        targets = insertion_targets(cache,state,rows,samples,tip,geometry,frame_edge_m=frame_edge_m,
            hardware_height_bounds=hardware_height_bounds,config=config,goal_reference=goal_reference)
        targets['face_offset_local'] = tip[:,None].expand_as(targets['endpoint'])
    # As for approach grasps, screen the actual command goal before planning a
    # route to it. Both the followup FK and the path keep these exact values.
    targets['endpoint'] = published_tensor(targets['endpoint'])
    targets['orientation'] = published_tensor(targets['orientation'])
    feasible = targets['feasible'].clone()
    diagnostics = {'geometric_goals':feasible.sum(-1)}
    diagnostics.update({'geometry_'+key: value
                        for key,value in targets.get('geometry_check_counts',{}).items()})
    # Screen target IK before spending any roadmap queries.
    if contact_panel:
        owner,column = torch.where(feasible)
        signs = targets['endpoint'].new_tensor([[x,y,z]for x in(-1,1)for y in(-1,1)for z in(-1,1)])
        corners = geometry.centers[:,:,None]+torch.einsum('njac,njka->njkc',geometry.axes,
            signs[None,None]*geometry.halves[:,:,None])
        for begin in range(0,len(owner),512):
            oi,ci=owner[begin:begin+512],column[begin:begin+512]
            world=targets['endpoint'][oi,ci,None,None]+quat_rotate(targets['orientation'][oi,ci,None,None],corners[oi])
            feasible[oi,ci] &= scene.clear(rows[oi],world,world.new_full((3,),.003)).all(-1)
    owner,column = torch.where(feasible)
    root = state['root_states'][rows[owner]]
    solved = solve_pose_targets(targets['endpoint'][owner,column],targets['orientation'][owner,column],
        base_position_world=root[:,:3],base_orientation_world_xyzw=root[:,[4,5,6,3]],
        initial_arm_joint_positions=state['dof_pos'][rows[owner]][:,joint_ids],joint_limits=limits,
        deduplicate_requests=True)
    # Match the prospective station check and dense route certification. The
    # solver's orientation residual is sin(angle/2), not an angle in radians.
    angular_error = 2*torch.asin(solved.orientation_error.norm(dim=-1).clamp(0,1))
    feasible[owner,column] &= (solved.position_error.norm(dim=-1)<=config.position_tolerance_m)&(angular_error<=math.radians(1))
    goal_joints = targets['endpoint'].new_zeros((*feasible.shape,6))
    goal_joints[owner,column] = solved.arm_joint_positions
    diagnostics['ik_goals'] = feasible.sum(-1)
    feasible=unique_insertion_goals(targets['endpoint'],targets['orientation'],feasible)
    diagnostics['unique_ik_goals'] = feasible.sum(-1)
    for key in ('goal_followup_attempts','route_attempts','route_found','capacity_rejected','residual_rejected','collision_rejected','wall_rejected','continuation_rejected','wall_repair_attempts','wall_repair_success','scene_repair_attempts','scene_repair_success'):
        diagnostics[key] = torch.zeros(len(rows),device=rows.device,dtype=torch.long)
    n,capacity = len(rows),cache.max_samples
    from gr00t.rl.robot_control.ee_commands import ee_command_start, ee_command_route_state
    start, start_q = ee_command_start(state, rows)
    positions = start[:,None].double().expand(-1,capacity,-1).clone()
    orientations = start_q[:,None].double().expand(-1,capacity,-1).clone()
    lengths = torch.ones(n,device=rows.device,dtype=torch.long)
    chosen = torch.full_like(lengths,-1)
    pending = feasible.clone()
    wall = FirstPullArmWallGPU(device=rows.device) if wall_checker is None else wall_checker
    while ((chosen<0)&pending.any(-1)).any():
        if hasattr(goal_acceptor, 'begin_batch'):
            goal_acceptor.begin_batch()
        active,column=_next_route_goal_batch(pending,chosen,diagnostics['route_attempts'],
            targets,goal_joints,goal_acceptor,diagnostics)
        if not len(active):continue
        diagnostics['route_attempts'].index_add_(0,active,torch.ones_like(active))
        rr = rows[active]
        local = ee_command_route_state(state, rr)
        local['arm_joint_positions'] = state['dof_pos'][rr][:,joint_ids]
        angle = cache.hinge_axis_sign[rr]*state['door_joint_position'][rr,cache.hinge_idx[rr]]
        local['panel_normal'] = _yaw_rotate(angle,cache.door_normal[rr])
        local['panel_tangent'] = _yaw_rotate(angle,cache.tangent[rr])
        g = geometry.select(active)
        end=targets['endpoint'][active,column]
        end_q=targets['orientation'][active,column]
        from gr00t.rl.auto_open.insertion_templates import certified_insertion_path
        certificate,template_attempts,route_kind,route_found=certified_insertion_path(cache,state,rr,
            local,end,end_q,limits,joint_ids,g,scene,cad_scene,wall,config,dt,
            frame_edge_m[active],wall_front_m[active],panel_index)
        diagnostics['route_found'].index_add_(0,active,route_found.long())
        if 'template_attempts' not in diagnostics:
            diagnostics['template_attempts']=torch.zeros(len(rows),device=rows.device,dtype=torch.long)
            diagnostics['selected_route_kind']=torch.full((len(rows),),-1,device=rows.device,dtype=torch.long)
        diagnostics['template_attempts'].index_add_(0,active,template_attempts)
        diagnostics['selected_route_kind'][active]=route_kind
        ids=torch.arange(len(active),device=rows.device)
        selected=active
        timed=g
        actual_rows=rr
        ll=certificate['pretime_lengths']
        overflow=certificate['capacity_rejected']
        for key in ('capacity_rejected','residual_rejected','collision_rejected','wall_rejected'):
            diagnostics[key].index_add_(0,selected,certificate[key].long())
        def recertify(local,proposal,orientation):
            return certify_insertion_route(proposal,orientation,ll[local],overflow[local],
                end[local],end_q[local],timed.select(local),scene,wall,state,actual_rows[local],
                joint_ids,limits,config,dt,cache,frame_edge_m[selected[local]],
                wall_front_m[selected[local]])
        repairs,repaired = repair_insertion_wall_clearance(certificate,
            cache.door_normal[actual_rows],recertify)
        # Attribute retries to the original veto rather than calling a latch
        # collision a wall rejection. Every proposal uses the same certificate.
        for category,mask in (('wall',certificate['wall_rejected']),
                              ('scene',certificate['collision_rejected'])):
            diagnostics[category+'_repair_attempts'].index_add_(0,selected,repairs*mask.long())
            diagnostics[category+'_repair_success'].index_add_(0,selected,(repaired&mask).long())
        pp,qq,nn,valid=(certificate[key]for key in ('positions','orientations','lengths','valid'))
        # Several alternatives of one owner can pass in the same query batch.
        # Keep the earliest original candidate, exactly as serial search would.
        first=torch.full_like(chosen,feasible.shape[1])
        first.scatter_reduce_(0,selected[valid],column[ids][valid],reduce='amin')
        valid &= column[ids]==first[selected]
        keep = selected[valid];chosen[keep]=column[ids][valid]
        if hasattr(goal_acceptor, 'on_selected'):
            goal_acceptor.on_selected(keep, end[valid], end_q[valid])
        positions[keep],orientations[keep],lengths[keep]=pp[valid],qq[valid],nn[valid]
    index = chosen.clamp_min(0);batch=torch.arange(n,device=rows.device)
    return dict(positions=positions,orientations=orientations,lengths=lengths,valid=chosen>=0,
        endpoint=targets['endpoint'][batch,index],orientation=targets['orientation'][batch,index],
        contact_point=targets['contact_point'][batch,index],face_offset_local=targets['face_offset_local'][batch,index],
        candidate_feasible=feasible,selected=chosen,diagnostics=diagnostics)
