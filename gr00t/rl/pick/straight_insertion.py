"""A fixed insertion line, followed by Cartesian feedback; no feasibility gate."""
import torch

from gr00t.rl.robot_control.precision import planning_precision
from gr00t.rl.robot_control.motion_math import _quat_distance
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.pick.insertion import balanced_placement, tool_cloud, nominal_insertion_direction
from gr00t.rl.pick.pocket import gripper_pocket_geometry, gripper_contact_profiles
from gr00t.rl.pick.root_clearance import root_surface_clearance
from gr00t.rl.pick.planning import retime_grasp_approach_batch

ROOT_DISTANCE_M = .006
TIP_SUPPORT_DISTANCE_M = .006


def finger_surfaces(collision, reference):
    from gr00t.rl.pick.jaw_geometry import fixed_jaw_surface
    fixed = fixed_jaw_surface(collision, reference)
    _, moving = collision._gripper_local_surfaces(reference)
    return fixed, moving


@planning_precision
def insertion_start(state, points, mask, q, standoff, collision, *, basket=None, target_geometry=None, preview_mask=None):
    """Choose lateral placement ONCE, before approaching the line's start."""
    local_state = dict(state, ee_orn=q)
    # This is solely a geometric centering seed, never a minimum-entry rule.
    local, _ = tool_cloud(local_state, points, mask)
    lo = local.masked_fill(~mask[..., None], torch.inf).amin(1)
    hi = local.masked_fill(~mask[..., None], -torch.inf).amax(1)
    pocket = gripper_pocket_geometry(str(points.device), points.dtype)
    center = points.new_zeros(len(points), 1, 1, 3)
    center[:, 0, 0, 0] = pocket['front_x'] - (hi[:, 0]-lo[:, 0])/2
    center[:, 0, 0, 1] = -(lo[:, 1]+hi[:, 1])/2
    placed = balanced_placement(local, center, gripper_contact_profiles(str(points.device)))
    capture = state['object_state'][:, :3] - _quat_rotate(q, placed[:, 0, 0])
    axis = nominal_insertion_direction(q)
    # Same axial standoff as pregrasp; only its transverse placement changes.
    relative = placed[:, 0, 0].clone()
    relative[:, 0] = pocket['front_x'] + standoff - lo[:, 0]
    start = state['object_state'][:, :3] - _quat_rotate(q, relative)
    preview_found = torch.ones(len(points), device=points.device, dtype=torch.bool)
    diagnostic = {}
    if target_geometry is not None:
        # A tilted wrist does not make the insertion line tilt: top translation
        # stays world-down, side translation stays horizontal. Center the chosen
        # capture section at the actual geometric stop, not at the staging pose.
        # This is a bounded preplanning solve, never execution feedback.
        preview = {key: state[key] for key in ('object_state', 'root_states')}
        preview.update(ee_orn=q, insertion_axis_world=axis)
        world = _quat_rotate(state['object_state'][:,None,3:7], points) + state['object_state'][:,None,:3]
        preview['support_z'] = world[...,2].masked_fill(~mask, torch.inf).amin(-1)
        if basket is not None:
            roots = state['root_states']
            point = basket.floor_upper.to(roots).expand(len(roots),-1).clone()
            point[:,:2] = 0
            preview['support_point_world'] = roots[:,:3] + _quat_rotate(roots[:,3:7],point)
            preview['support_normal_world'] = _quat_rotate(roots[:,3:7], roots.new_tensor([0,0,1]))
        # Parallel tool/translation axes already keep the transverse section.
        tool_axis = _quat_rotate(q, q.new_tensor([1,0,0]))
        needs_preview = (tool_axis-axis).norm(dim=-1) > 1e-5
        if preview_mask is not None:
            needs_preview &= preview_mask
        tilted = torch.where(needs_preview)[0]
        if len(tilted):
            selected = {k:v[tilted] for k,v in preview.items()}
            target = target_geometry.select(tilted)
            for iteration in range(6):
                selected['ee_pos'] = start[tilted]
                end, extent = insertion_endpoint(selected,
                                                  collision=collision, target_geometry=target)
                found = extent['endpoint_found']
                preview_found[tilted] &= found
                # Keep successful candidates in the batched centering solve.
                tilted = tilted[found]
                if not len(tilted):
                    break
                selected = {k: v[found] for k, v in selected.items()}
                target = target.select(torch.where(found)[0])
                end = end[found]
                inverse = q[tilted].clone(); inverse[:,1:] *= -1
                relative_end = _quat_rotate(inverse, state['object_state'][tilted,:3]-end)
                # Correct only the third coordinate. Preserve the existing
                # closing-direction placement and the axial staging budget.
                direction = axis[tilted]
                closing = _quat_rotate(q[tilted], q.new_tensor([0,0,1]))
                width = torch.linalg.cross(direction, closing)
                width = width / width.norm(dim=-1,keepdim=True).clamp_min(1e-8)
                tool_width = _quat_rotate(q[tilted], q.new_tensor([0,1,0]))
                error = relative_end[:,1] + (lo[tilted,1]+hi[tilted,1])/2
                projection = (width*tool_width).sum(-1)
                delta = width * (error/projection)[:,None]
                start[tilted] += delta
                if bool((delta.norm(dim=-1) < 1e-5).all()):
                    break
            diagnostic['endpoint_centering_iterations'] = iteration+1
    if basket is not None:
        roots = state['root_states']
        inverse = roots[:, 3:7].clone(); inverse[:, 1:] *= -1
        world = _quat_rotate(state['object_state'][:, None, 3:7], points)+state['object_state'][:, None, :3]
        body = _quat_rotate(inverse[:, None], world-roots[:, None, :3])
        low = body.masked_fill(~mask[..., None], torch.inf).amin(1)
        high = body.masked_fill(~mask[..., None], -torch.inf).amax(1)
        mid = (low+high)/2
        directions = points.new_tensor([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0]])
        probes = mid[:, None, None].expand(-1,4,3,-1).clone()
        probes[:,:,:,2] = torch.stack((low[:,2],mid[:,2],high[:,2]),-1)[:,None]
        _, normals, distances = basket.geometry.rays(probes, probes+directions[None,:,None]*.6)
        halfwidth = torch.stack((high[:,0]-low[:,0],high[:,0]-low[:,0],high[:,1]-low[:,1],high[:,1]-low[:,1]),-1)/2
        gaps = (distances-halfwidth[:,:,None]).masked_fill(normals[...,:2].norm(dim=-1)<.8, torch.inf).amin(-1)
        gap, side = gaps.min(-1)
        inward = _quat_rotate(roots[:,3:7],-directions[side])
        fixed, moving = finger_surfaces(collision, start)
        clouds = [fixed,moving]
        centers=[]
        # Two physical jaws, not per-environment iteration.
        for cloud in clouds:
            section = (cloud[None,:,0]>=lo[:,0:1]+center[:,0,:,0]-1e-6) & (cloud[None,:,0]<=hi[:,0:1]+center[:,0,:,0]+1e-6)
            section = torch.where(section.any(-1)[:,None],section,torch.ones_like(section))
            cloud_world = _quat_rotate(q[:,None], cloud[None])+capture[:,None]-state['object_state'][:,None,:3]
            projection = (cloud_world*inward[:,None]).sum(-1)
            lower = projection.masked_fill(~section, torch.inf).amin(-1)
            upper = projection.masked_fill(~section,-torch.inf).amax(-1)
            centers.append((lower+upper)/2)
        jaw_center = torch.stack(centers,-1).amin(-1)
        obj_proj = ((world-state['object_state'][:,None,:3])*inward[:,None]).sum(-1)
        object_near = obj_proj.masked_fill(~mask,torch.inf).amin(-1)
        # If the nominal equal-margin pose does not fit, place the wall jaw
        # toward the middle of the actual gap. Intersections are permitted.
        desired_center = object_near-gap/2
        move = (desired_center-jaw_center).clamp_min(0)
        move = torch.where(torch.isfinite(gap),move,0)
        transverse = inward-(inward*axis).sum(-1,keepdim=True)*axis
        shift = transverse*move[:,None]/transverse.square().sum(-1,keepdim=True).clamp_min(1e-8)
        start = start+shift
        diagnostic.update(start_wall_gap_m=gap,start_wall_side=side,start_wall_adjustment_world_m=shift,
                          start_wall_finger_center_target_m=desired_center)
    diagnostic['endpoint_preview_found'] = preview_found
    diagnostic['lateral_placement_world_m'] = start
    return start, diagnostic


@planning_precision
def insertion_endpoint(state, *, collision, target_geometry):
    """Existing palm/top-support stop geometry, without timing or execution."""
    start = state['ee_pos'].clone()
    q = state['ee_orn'].clone()
    axis = state.get('insertion_axis_world', nominal_insertion_direction(q))
    axis = axis/axis.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    top = axis[:,2] < -.7
    fixed, moving = finger_surfaces(collision,start)
    # Distal caps of both jaws at the commanded 60deg aperture.
    tips = torch.cat((fixed[fixed[:,0]>=fixed[:,0].max()-1e-5],moving[moving[:,0]>=moving[:,0].max()-1e-5]))
    tip_world = _quat_rotate(q[:,None],tips[None])+start[:,None]
    normal = state.get('support_normal_world',start.new_tensor([0,0,1]).expand_as(start))
    support_point = state.get('support_point_world',torch.cat((start[:,:2],state['support_z'][:,None]),-1))
    height = ((tip_world-support_point[:,None])*normal[:,None]).sum(-1).amin(-1)
    toward = -(axis*normal).sum(-1)
    floor_length = ((height-TIP_SUPPORT_DISTANCE_M)/toward.clamp_min(1e-8)).clamp_min(0)
    floor_length = torch.where(top,floor_length,torch.inf)
    distance = start.new_zeros(len(start))
    complete = torch.zeros(len(start),device=start.device,dtype=torch.bool)
    # Sphere tracing measures the same finite inner-palm surface. It cannot
    # generate transverse motion, rotate the wrist, or reject an environment.
    trace_iterations = 0
    for _ in range(256):
        if bool(complete.all()):break
        pos = start+distance[:,None]*axis
        gap = root_surface_clearance(target_geometry,pos,q,maximum_distance_m=.08,query_mask=~complete)
        trace_iterations += 1
        complete |= (gap<=ROOT_DISTANCE_M+.00002)|(distance>=floor_length)
        advance = (gap-ROOT_DISTANCE_M).clamp_min(0)
        distance = torch.where(complete,distance,torch.minimum(distance+advance,floor_length))
    found = complete & torch.isfinite(distance)
    distance = torch.where(found, distance, 0)
    goal = start+distance[:,None]*axis
    root_gap = root_surface_clearance(target_geometry,goal,q,maximum_distance_m=.08)
    support_gap = height-distance*toward
    return goal, dict(start=start, q=q, axis=axis, top=top, tip_world=tip_world,
                      fixed_tip_x=fixed[:,0].max(), distance=distance, root_gap=root_gap,
                      support_gap=support_gap, trace_iterations=trace_iterations, endpoint_found=found)


@planning_precision
def plan_straight_insertion(state, points, mask, dt, *, capacity=4096, collision, target_geometry):
    """Use the measured start and wrist; solve only distance along one axis."""
    goal, extent = insertion_endpoint(state, collision=collision,
                                      target_geometry=target_geometry)
    start, q, axis, top = (extent[k] for k in ('start', 'q', 'axis', 'top'))
    tip_world, distance = (extent[k] for k in ('tip_world', 'distance'))
    world = _quat_rotate(state['object_state'][:,None,3:7],points)+state['object_state'][:,None,:3]
    root_gap, support_gap = extent['root_gap'], extent['support_gap']
    trace_iterations = extent['trace_iterations']
    # Retiming only: enter the target's axial envelope at the original
    # low-speed scale. Neither the line nor the endpoint changes.
    tip_front = (tip_world * axis[:, None]).sum(-1).amax(-1)
    target_front = (world * axis[:, None]).sum(-1).masked_fill(~mask, torch.inf).amin(-1)
    free_distance = (target_front - tip_front).clamp_min(0)
    capture_distance = (distance - free_distance + .010).clamp_min(.060).minimum(distance)
    accelerated = top & (free_distance >= .20)
    slow_path, _ = retime_grasp_approach_batch(torch.stack((start,goal),1),
        q[:,None].expand(-1,2,-1),goal,dt,capacity=capacity,
        transit_speed_m_s=.035,capture_speed_m_s=.035)
    # Short top insertions keep the original quintic shape, with a modest
    # 50 mm/s peak. Side insertion retains the original 35 mm/s profile.
    moderate_path, _ = retime_grasp_approach_batch(torch.stack((start,goal),1),
        q[:,None].expand(-1,2,-1),goal,dt,capacity=capacity,
        transit_speed_m_s=.050,capture_speed_m_s=.050)
    slow_path = tuple(torch.where(top.reshape((-1,)+(1,)*(moderate.ndim-1)),moderate,slow)
                      for moderate,slow in zip(moderate_path,slow_path))
    fast_path = retime_straight_insertion(start, goal, q, dt, capacity=capacity,
                                        capture_distance=capture_distance)
    path = tuple(torch.where(accelerated.reshape((-1,)+(1,)*(fast.ndim-1)),fast,slow)
                 for fast,slow in zip(fast_path,slow_path))
    inverse=q.clone();inverse[:,1:]*=-1
    local = _quat_rotate(inverse[:,None],world-goal[:,None])
    near = local[...,0].masked_fill(~mask,torch.inf).amin(-1)
    far = local[...,0].masked_fill(~mask,-torch.inf).amax(-1)
    tip = extent['fixed_tip_x']
    found = extent['endpoint_found']
    path = (
        torch.where(found[:, None, None], path[0], start[:, None]),
        torch.where(found[:, None, None], path[1], q[:, None]),
        torch.where(found, path[2], torch.ones_like(path[2])),
    )
    return path,dict(insertion_start_world_m=start,grasp_goal_world_m=goal,grasp_orientation_world_wxyz=q,
                     insertion_axis_world=axis,insertion_distance_m=distance,opening_angle_rad=start.new_full((len(start),),torch.pi/3),
                     root_distance_m=root_gap,tip_support_distance_m=support_gap,
                     endpoint_at_support=top&(support_gap<=TIP_SUPPORT_DISTANCE_M+.00002),
                     endpoint_at_root=root_gap<=ROOT_DISTANCE_M+.00002,
                     object_entry_depth_m=tip-near,object_axis_extent_m=far-near,
                     depth_search_found=found,
                     reference_object_state_world=state['object_state'],root_trace_iterations=trace_iterations,
                     selection_policy='fixed_start_direction_wrist_root_or_top_support_endpoint',
                     length_source='single_straight_line_no_feasibility_rejection')


@planning_precision
def retime_straight_insertion(start, goal, orientation, dt, *, capacity=4096, capture_distance=None):
    """Fast free-space transit; slow before the fingertips enter target envelope."""
    distance = (goal - start).norm(dim=-1)
    if capture_distance is None:
        capture_distance = torch.minimum(distance, distance.new_full(distance.shape, .080))
    scale = (distance / .006).clamp(max=1).sqrt().clamp_min(1e-6)
    capture_distance = torch.maximum(capture_distance, .006*scale.square()).minimum(distance)
    transit = distance-capture_distance
    full_transit = transit > .020
    # A raised-cosine start/deceleration fits even short free-space transits.
    capture = .030 * scale
    ta = torch.where(full_transit, .4, .2 * scale)
    td = torch.where(full_transit, .4, .2 * scale)
    tf = .2 * scale
    peak = ((2*transit-capture*td)/(ta+td)).clamp(max=.15)
    peak = torch.where(full_transit, torch.maximum(peak,capture),capture)
    acceleration_distance=peak*ta/2
    deceleration_distance=torch.where(full_transit,(peak+capture)*td/2,torch.zeros_like(distance))
    td=torch.where(full_transit,td,torch.zeros_like(td))
    cruise_distance=torch.where(full_transit,(transit-acceleration_distance-deceleration_distance).clamp_min(0),torch.zeros_like(distance))
    stop_distance=capture*tf/2
    capture_length=(distance-acceleration_distance-deceleration_distance-cruise_distance-stop_distance).clamp_min(0)
    tc=cruise_distance/peak.clamp_min(1e-9)
    ts=capture_length/capture.clamp_min(1e-9)
    duration=ta+tc+td+ts+tf
    length=(duration/dt).ceil().long().clamp_min(1)+1
    if bool((length>capacity).any()):raise ValueError('Insertion timing exceeds trajectory storage')
    index=torch.arange(capacity,device=start.device)[None]
    t=(index.to(start.dtype)/(length[:,None]-1)).clamp_max(1)*duration[:,None]
    ta,tc,td,ts,tf,v,w=[x[:,None] for x in (ta,tc,td,ts,tf,peak,capture)]
    u=t.clamp_min(0).minimum(ta)
    progress=.5*v*(u-ta/torch.pi*torch.sin(torch.pi*u/ta))
    u=(t-ta).clamp_min(0).minimum(tc);progress+=v*u
    u=(t-ta-tc).clamp_min(0).minimum(td)
    progress+=.5*(v+w)*u+.5*(v-w)*td/torch.pi*torch.sin(torch.pi*u/td.clamp_min(1e-9))
    u=(t-ta-tc-td).clamp_min(0).minimum(ts);progress+=w*u
    u=(t-ta-tc-td-ts).clamp_min(0).minimum(tf)
    progress+=.5*w*(u+tf/torch.pi*torch.sin(torch.pi*u/tf))
    fraction=progress/distance[:,None].clamp_min(1e-12)
    positions=start[:,None]+fraction[...,None]*(goal-start)[:,None]
    positions=torch.where((index>=length[:,None]-1)[...,None],goal[:,None],positions)
    positions[:,0]=start
    return positions,orientation[:,None].expand(-1,capacity,-1).clone(),length


class StraightInsertionFeedback:
    """Correct axial and transverse error; stalled tracking completes insertion."""
    def __init__(self,count,device):
        self.offset=torch.zeros(count,3,device=device)
        self.anchor=torch.zeros_like(self.offset)
        self.axis=torch.zeros_like(self.offset);self.axis[:,2]=-1
        self.top=torch.zeros(count,device=device,dtype=torch.bool)
        self.orientation_anchor=torch.zeros(count,4,device=device);self.orientation_anchor[:,0]=1
        self.still_time=torch.zeros(count,device=device)
        self.correction_time=torch.zeros(count,device=device)
        self.stalled=torch.zeros(count,device=device,dtype=torch.bool)

    def begin(self,rows,actual,orientation=None):
        self.offset[rows]=0;self.anchor[rows]=actual
        if orientation is not None:
            self.orientation_anchor[rows]=orientation
            self.axis[rows]=nominal_insertion_direction(orientation)
            self.top[rows]=self.axis[rows,2]<-.7
        self.still_time[rows]=0;self.correction_time[rows]=0;self.stalled[rows]=False

    def command(self,rows,reference,actual,dt):
        error=reference-actual
        error=torch.where(error.abs()<=.0005,0.,error)
        delta=(1.5*dt*error).clamp(-.02*dt,.02*dt)
        # Restrict only large transverse integral accumulation during top
        # insertion. Axial slew and small-error integral gain stay unchanged.
        axis=self.axis[rows]
        axial=(delta*axis).sum(-1,keepdim=True)*axis
        transverse=delta-axial
        limited=transverse*(.010*dt/transverse.norm(dim=-1,keepdim=True).clamp_min(.010*dt))
        delta=torch.where(self.top[rows,None],axial+limited,delta)
        self.offset[rows]+=delta
        return reference+self.offset[rows]

    def observe(self,rows,actual,reference,dt,actual_orientation=None,reference_orientation=None):
        moved=(actual-self.anchor[rows]).norm(dim=-1)>=.001
        if actual_orientation is not None:
            moved |= _quat_distance(actual_orientation,self.orientation_anchor[rows])>=.01
            self.orientation_anchor[rows]=torch.where(moved[:,None],actual_orientation,self.orientation_anchor[rows])
        self.anchor[rows]=torch.where(moved[:,None],actual,self.anchor[rows])
        correcting=(reference-actual).norm(dim=-1)>.004
        if actual_orientation is not None:
            correcting |= _quat_distance(actual_orientation,reference_orientation)>.06
        self.still_time[rows]=torch.where(moved|~correcting,0.,self.still_time[rows]+dt)
        self.correction_time[rows]=torch.where(correcting,self.correction_time[rows]+dt,0.)
        self.stalled[rows]=(self.still_time[rows]>=1.5)&(self.correction_time[rows]>=1.5)
        return self.stalled[rows]
