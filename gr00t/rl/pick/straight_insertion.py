"""A fixed insertion line, followed by Cartesian feedback; no feasibility gate."""
import math
import torch
from gr00t.rl.scene.prism_clearance import prism_clearance

from gr00t.rl.robot_control.precision import planning_precision
from gr00t.rl.robot_control.motion_math import _quat_distance
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.pick.insertion import tool_cloud, nominal_insertion_direction
from gr00t.rl.pick.pocket import gripper_pocket_geometry
from gr00t.rl.pick.root_clearance import root_axial_clearance
from gr00t.rl.pick.planning import retime_grasp_approach_batch

ROOT_DISTANCE_M = .006
TIP_SUPPORT_DISTANCE_M = .006
SIDE_CLEARANCE_DEPTH_M = .05


def finger_surfaces(collision, reference):
    from gr00t.rl.pick.jaw_geometry import fixed_jaw_surface
    fixed = fixed_jaw_surface(collision, reference)
    _, moving = collision._gripper_local_surfaces(reference)
    return fixed, moving


@planning_precision
def insertion_start(state, points, mask, q, standoff, collision, *, basket=None, target_geometry=None, preview_mask=None, target_center=None, obstacle_geometry=None, apply_wall_adjustment=True):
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
    from gr00t.rl.pick.reference_placement import target_volume_centers, center_reference_position
    if target_center is None:
        target_center = target_volume_centers(points, mask, state['object_state'])
    capture = state['object_state'][:, :3] - _quat_rotate(q, center[:, 0, 0])
    axis = nominal_insertion_direction(q)
    # Same axial standoff as pregrasp; only its transverse placement changes.
    relative = center[:, 0, 0].clone()
    relative[:, 0] = pocket['front_x'] + standoff - lo[:, 0]
    start = state['object_state'][:, :3] - _quat_rotate(q, relative)
    # CG' alignment replaces equal jaw margins as the nominal placement.
    # It is a baseline, not a constraint to reapply after wall accommodation.
    start, reference_shift = center_reference_position(start, q, target_center)
    capture = capture + reference_shift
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
    # Endpoint previews can change transverse placement. Complete the nominal
    # reference before applying the wall exception; never recenter after it.
    start, preview_shift = center_reference_position(start, q, target_center)
    capture = capture + preview_shift
    diagnostic['reference_centering_shift_world_m'] = reference_shift + preview_shift
    if apply_wall_adjustment and (basket is not None or obstacle_geometry is not None):
        start, wall_detail = plane_side_placement(
            state, world_points=None, points=points, mask=mask, q=q,
            start=start, axis=axis, basket=basket, obstacle_geometry=obstacle_geometry)
        diagnostic.update(wall_detail)
    diagnostic['endpoint_preview_found'] = preview_found
    diagnostic['lateral_placement_world_m'] = start
    return start, diagnostic


def plane_side_placement(state, *, world_points, points, mask, q, start, axis,
                         basket=None, obstacle_geometry=None):
    """Expand the target's projection along both transverse sides of AFC.

    Query each outside side over the full gripper width, not isolated planes.
    Search at most 50 mm from the target entry end, with 6 mm support clearance
    for top grasps. Retain both side bounds;
    a closer wall outside this plane cannot suppress a constraining side.
    This is an ideal fingertip placement, not a full-gripper collision proof.
    """
    from gr00t.rl.pick.reference_placement import _open_fingertips
    tips = _open_fingertips().to(start)
    fingers = start[:, None] + _quat_rotate(q[:, None], tips[None])
    c = fingers.mean(1)
    af = fingers[:, 1] - fingers[:, 0]
    transverse = af - (af * axis).sum(-1, keepdim=True) * axis
    transverse = transverse / transverse.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    normal = torch.linalg.cross(axis, transverse)
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    world = world_points
    if world is None:
        world = (_quat_rotate(state['object_state'][:, None, 3:7], points)
                 + state['object_state'][:, None, :3])
    projected = world - ((world-c[:, None])*normal[:, None]).sum(-1, keepdim=True)*normal[:, None]
    projected = torch.where(mask[..., None], projected, c[:, None])
    directions = transverse[:, None] * start.new_tensor([-1., 1.])[None, :, None]
    # Conservative transverse bounds of the target projection.
    # Each side is one continuous OUTSIDE prism. The target's central body is
    # not shared by both queries: an obstruction below it must not zero both
    # side gaps. There are no sampled width planes.
    coordinate = ((projected-c[:, None])*transverse[:, None]).sum(-1)
    axial = ((projected-c[:, None])*axis[:, None]).sum(-1)
    low = axial.masked_fill(~mask, torch.inf).amin(-1, keepdim=True)
    high = axial.masked_fill(~mask, -torch.inf).amax(-1, keepdim=True)
    high = torch.minimum(high, low + SIDE_CLEARANCE_DEPTH_M)
    # A top grasp only needs the upper grasping band, never the whole height
    # down to the support. Use the same support plane and 6 mm margin as the
    # insertion endpoint; do not classify or remove obstacle mesh faces.
    support_normal = state.get('support_normal_world', start.new_tensor([0., 0., 1.]).expand_as(start))
    support_z = state.get('support_z', world[..., 2].masked_fill(~mask, torch.inf).amin(-1))
    support_point = state.get('support_point_world', torch.cat((c[:, :2], support_z[:, None]), -1))
    denominator = (axis * support_normal).sum(-1, keepdim=True)
    support_limit = (TIP_SUPPORT_DISTANCE_M - ((c-support_point)*support_normal).sum(-1, keepdim=True)) / denominator.clamp_max(-1e-8)
    top = (axis[:, 2:3] < -.7) & (denominator < -1e-8)
    high = torch.where(top, torch.minimum(high, support_limit), high)
    high = torch.maximum(low, high)  # No usable band: zero-volume query.
    edge = torch.stack((coordinate.masked_fill(~mask, torch.inf).amin(-1),
                        coordinate.masked_fill(~mask, -torch.inf).amax(-1)), -1)
    origins = (c[:, None]+edge[:, :, None]*transverse[:, None]
               + ((low+high)/2)[:, :, None]*axis[:, None])[:, :, None]
    from gr00t.rl.pick.reference_placement import _open_gripper_points
    inverse_q = q.clone(); inverse_q[:, 1:] *= -1
    local_normal = _quat_rotate(inverse_q, normal)
    local_gripper = _open_gripper_points().to(start)-tips.mean(0)
    width_projection = torch.einsum('vd,nd->nv', local_gripper, local_normal)
    width_bounds = torch.stack((width_projection.amin(-1), width_projection.amax(-1)), -1)
    # Numerical boundary exclusion is separate from the physical 6 mm margin.
    axial_half = ((high-low)/2-1e-6).clamp_min(0)[:, :, None].expand(-1, 2, 1)
    lower = torch.stack((-axial_half, torch.zeros_like(axial_half),
                         width_bounds[:, None, None, 0].expand(-1, 2, 1)), -1)
    upper = torch.stack((axial_half, start.new_full((len(start), 2, 1), .6),
                         width_bounds[:, None, None, 1].expand(-1, 2, 1)), -1)
    query_axis = axis[:, None, None].expand_as(origins)
    query_side = directions[:, :, None].expand_as(origins)
    query_normal = normal[:, None, None].expand_as(origins)
    geometry = obstacle_geometry
    # The full world scene includes the basket, props and room obstacles.
    # A basket model must never replace that scene with basket-only geometry.
    # Local-frame fallback remains for standalone basket geometry callers.
    if geometry is None and basket is not None:
        roots = state['root_states']
        inverse = roots[:, 3:7].clone(); inverse[:, 1:] *= -1
        origins_local = _quat_rotate(inverse[:, None, None], origins-roots[:, None, None, :3])
        query_axis = _quat_rotate(inverse[:, None, None], query_axis)
        query_side = _quat_rotate(inverse[:, None, None], query_side)
        query_normal = _quat_rotate(inverse[:, None, None], query_normal)
        geometry = basket.geometry
    else:
        origins_local = origins
    distances = prism_clearance(geometry, origins_local, query_axis, query_side,
                               query_normal, lower, upper)
    gaps = distances.squeeze(-1)
    tip_coordinate = ((fingers-c[:, None])*transverse[:, None]).sum(-1)
    desired = edge + start.new_tensor([-1., 1.])[None]*gaps/2
    lower = desired[:, 0]-tip_coordinate.amin(-1)
    upper = desired[:, 1]-tip_coordinate.amax(-1)
    lower = torch.where(torch.isfinite(gaps[:, 0]), lower, -torch.inf)
    upper = torch.where(torch.isfinite(gaps[:, 1]), upper, torch.inf)
    conflict = lower > upper
    shift_amount = torch.maximum(lower, torch.minimum(torch.zeros_like(lower), upper))
    # A narrow channel may have no displacement satisfying both ideal bounds.
    # Balance their violations; expose the conflict without rejecting the line.
    shift_amount = torch.where(conflict, (lower+upper)/2, shift_amount)
    shift = shift_amount[:, None]*transverse
    selected_gap, selected_side = gaps.min(-1)  # diagnostics only, never selection logic
    selected_desired = desired.gather(1, selected_side[:, None]).squeeze(-1)
    selected_finger = torch.where(selected_side == 0, tip_coordinate.argmin(-1), tip_coordinate.argmax(-1))
    return start+shift, dict(
        start_plane_side_gaps_m=gaps, start_plane_transverse_world=transverse,
        start_prism_normal_interval_m=width_bounds,
        start_prism_axial_interval_m=torch.cat((low, high), -1),
        start_plane_side_object_edge_m=edge, start_plane_tip_coordinates_m=tip_coordinate,
        start_plane_shift_interval_m=torch.stack((lower, upper), -1),
        start_plane_side_conflict=conflict,
        start_wall_gap_m=selected_gap, start_wall_side=selected_side,
        start_wall_adjustment_world_m=shift,
        start_wall_finger_center_target_m=selected_desired,
        start_wall_finger=selected_finger)


@planning_precision
def insertion_endpoint(state, *, collision, target_geometry):
    """Stop at 6 mm axial palm gap or 6 mm top-grasp tip/support gap."""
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
    # Fixed wrist + straight translation makes the signed axial gap decrease
    # exactly by travel distance. No iterative Euclidean sphere trace is needed.
    start_root_gap = root_axial_clearance(target_geometry,start,q,axis)
    root_length = (start_root_gap-ROOT_DISTANCE_M).clamp_min(0)
    distance = torch.minimum(root_length,floor_length)
    found = torch.isfinite(start_root_gap) & torch.isfinite(distance)
    distance = torch.where(found, distance, 0)
    goal = start+distance[:,None]*axis
    root_gap = start_root_gap-distance
    support_gap = height-distance*toward
    return goal, dict(start=start, q=q, axis=axis, top=top, tip_world=tip_world,
                      fixed_tip_x=fixed[:,0].max(), distance=distance, root_gap=root_gap,
                      support_gap=support_gap, trace_iterations=0, endpoint_found=found,
                      root_gap_metric='signed_insertion_axis_projection')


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
                     root_gap_metric=extent['root_gap_metric'],
                     endpoint_at_support=top&(support_gap<=TIP_SUPPORT_DISTANCE_M+.00002),
                     endpoint_at_root=root_gap<=ROOT_DISTANCE_M+.00002,
                     object_entry_depth_m=tip-near,object_axis_extent_m=far-near,
                     depth_search_found=found,
                     reference_object_state_world=state['object_state'],root_trace_iterations=trace_iterations,
                     selection_policy='fixed_start_direction_wrist_axial_root_or_top_support_endpoint',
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
        self.still_steps=torch.zeros(count,device=device,dtype=torch.int32)
        self.correction_steps=torch.zeros_like(self.still_steps)
        self.stalled=torch.zeros(count,device=device,dtype=torch.bool)

    def begin(self,rows,actual,orientation=None):
        self.offset[rows]=0;self.anchor[rows]=actual
        if orientation is not None:
            self.orientation_anchor[rows]=orientation
            self.axis[rows]=nominal_insertion_direction(orientation)
            self.top[rows]=self.axis[rows,2]<-.7
        self.still_time[rows]=0;self.correction_time[rows]=0;self.stalled[rows]=False
        self.still_steps[rows]=0;self.correction_steps[rows]=0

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
        # Count constant-rate control ticks: float32 accumulation of 75 * .02
        # produces 1.4999991655 and otherwise misses the 1.5 s boundary.
        self.still_steps[rows]=torch.where(moved|~correcting,0,self.still_steps[rows]+1)
        self.correction_steps[rows]=torch.where(correcting,self.correction_steps[rows]+1,0)
        self.still_time[rows]=self.still_steps[rows]*dt
        self.correction_time[rows]=self.correction_steps[rows]*dt
        required_steps=math.ceil(1.5/dt)
        self.stalled[rows]=(self.still_steps[rows]>=required_steps)&(self.correction_steps[rows]>=required_steps)
        return self.stalled[rows]
