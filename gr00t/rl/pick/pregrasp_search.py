"""Bounded pose search for a reachable, collision-checked insertion start."""
import math
import torch

from gr00t.rl.robot_control.precision import planning_precision
from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.pose_planning import solve_pose_grid, PLANNING_POSITION_TOLERANCE_M
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
from gr00t.rl.pick.planning import retime_grasp_approach_batch
from gr00t.rl.robot_control.motion_planning import plan_ee_path
from gr00t.rl.pick.straight_insertion import insertion_start
from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path

CANDIDATE_COUNT = 135
ORIENTATION_CHOICES = 27
PLACEMENT_CHOICES = 5
ROUTE_CHOICES = 6
TILT_RAD = math.radians(15)


def select_state(state, rows):
    return {k: v[rows] for k, v in state.items()}


@planning_precision
def pose_candidates(state, points, mask, ground, nominal_q, profile, collision, geometry,
                    standoff, *, basket=False, target_geometry=None, diagnostics=None):
    """27 wrist choices x 5 bounded placements, with geometry-directed coverage.

    Center each wrist baseline using the open fingertips. Heading alternatives are
    useful for round side grasps; face/width-sensitive shapes retain equivalent
    face pairs. Grip locations are constructed from the contact surfaces and support plane.
    """
    n = len(points)
    zero = points.new_zeros(n)
    top = profile['top_allowed']
    forward = _quat_rotate(nominal_q, points.new_tensor([1, 0, 0]))
    heading = torch.atan2(forward[:, 1], forward[:, 0])
    toward = state['object_state'][:, :2] - state['root_states'][:, :2]
    delta = torch.atan2(toward[:, 1], toward[:, 0]) - heading
    delta = torch.atan2(delta.sin(), delta.cos())
    side_yaw = torch.stack((zero, delta, delta+math.pi/6, delta-math.pi/6,
                            delta+math.pi/3, delta-math.pi/3,
                            zero+math.pi/2, zero-math.pi/2, zero+math.pi), -1)
    fixed_yaw = points.new_tensor([0, math.pi/6, -math.pi/6, math.pi/3, -math.pi/3,
                                   math.pi, math.pi/2, -math.pi/2, math.pi]).expand(n, -1)
    yaw = torch.where(top[:, None], fixed_yaw, side_yaw)
    sensitive = profile['direction_sensitive']
    # Sensitive objects have equivalent 180deg choices, or two feasible face pairs.
    face_yaw = points.new_tensor([0, math.pi, 0, 0, 0, 0,
                                  math.pi/2, -math.pi/2, 0]).expand(n, -1)
    yaw = torch.where(sensitive[:, None], face_yaw, yaw)
    allowed = torch.ones(n, ORIENTATION_CHOICES, device=points.device, dtype=torch.bool)
    sensitive_allowed = torch.zeros(n, 9, device=points.device, dtype=torch.bool)
    sensitive_allowed[:, :2] = True
    both = (profile.get('direction_sensitive_two_axis', torch.zeros_like(top))
            & profile['top_long_axis_graspable_size'] & profile['top_short_axis_graspable_size'])
    sensitive_allowed[:, 6:8] = both[:, None]
    allowed[:, :9] &= ~sensitive[:, None] | sensitive_allowed
    half = yaw/2
    rotation = torch.stack((half.cos(), half*0, half*0, half.sin()), -1)
    heading_q = _quat_multiply(rotation, nominal_q[:, None])
    # Tilt the wrist relative to the insertion direction; the line itself stays
    # vertical for top grasps and horizontal for side grasps.
    # Uniform azimuth coverage of the existing 15-degree tilt cone. Apply
    # the same ring to both equivalent 180-degree grasps; no asset-specific axes.
    phi = torch.arange(8, device=points.device, dtype=points.dtype) * (math.pi/4)
    tilt = torch.stack((phi*0, phi.cos(), phi.sin()), -1)
    tilt_q = torch.cat((points.new_full((8, 1), math.cos(TILT_RAD/2)),
                        tilt*math.sin(TILT_RAD/2)), -1)
    reverse = points.new_tensor([0., 0., 0., 1.]).expand(n, -1)
    reverse_q = _quat_multiply(reverse, nominal_q)
    bases = torch.stack((nominal_q, reverse_q), 1)
    tilted = _quat_multiply(bases[:, :, None], tilt_q[None, None]).flatten(1, 2)
    roll = points.new_tensor([[1., 0., 0.], [-1., 0., 0.]])
    roll_q = torch.cat((points.new_full((2, 1), math.cos(TILT_RAD/2)),
                        roll*math.sin(TILT_RAD/2)), -1)
    rolled = _quat_multiply(nominal_q[:, None], roll_q[None])
    # Use the closest direction that the existing face rules permit.
    heads_forward = _quat_rotate(heading_q, points.new_tensor([1,0,0]))
    approach_cost = -(heads_forward[...,:2]*toward[:,None]).sum(-1)
    chosen_heading = approach_cost.masked_fill(~allowed[:,:9],torch.inf).argmin(-1)
    base = heading_q[torch.arange(n,device=points.device),chosen_heading]
    pitch_angle = points.new_tensor([-30, 30])*(math.pi/180)
    pitch_q = torch.stack(((pitch_angle/2).cos(),pitch_angle*0,(pitch_angle/2).sin(),pitch_angle*0),-1)
    rolls = torch.arange(8,device=points.device,dtype=points.dtype)*(math.pi/4)
    roll_q2 = torch.stack(((rolls/2).cos(),(rolls/2).sin(),rolls*0,rolls*0),-1)
    combinations = _quat_multiply(_quat_multiply(base[:,None,None],pitch_q[None,:,None]),roll_q2[None,None]).flatten(1,2)
    side_q = torch.cat((heading_q[:,:8],tilted[:,1:4],combinations),1)
    q = torch.where(top[:,None,None],torch.cat((heading_q,tilted,rolled),1),side_q)
    allowed[:,8] |= ~top
    # Use the duplicated pi-yaw slot and forbidden sensitive yaw slots
    # for body-directed leans; retain every distinct admitted top pose.
    down = points.new_tensor([0.,0.,-1.]).expand(n,-1)
    direction = torch.cat((toward,zero[:,None]),-1)
    norm = direction.norm(dim=-1,keepdim=True)
    direction = torch.where(norm > 1e-8, direction/norm.clamp_min(1e-8),
                            points.new_tensor([1.,0.,0.]))
    lean_axis = torch.linalg.cross(down,direction)
    lean_q = torch.cat((points.new_full((n,1),math.cos(math.pi/12)),lean_axis*math.sin(math.pi/12)),-1)
    lean_nominal = _quat_multiply(lean_q,nominal_q)
    lean_reverse = _quat_multiply(lean_q,reverse_q)
    q[:,8] = torch.where(top[:,None],lean_nominal,q[:,8])
    allowed[:,8] |= top
    half = math.sqrt(.5)
    left_axis = torch.stack((half*(lean_axis[:,0]-lean_axis[:,1]),half*(lean_axis[:,0]+lean_axis[:,1]),zero),-1)
    right_axis = torch.stack((half*(lean_axis[:,0]+lean_axis[:,1]),half*(-lean_axis[:,0]+lean_axis[:,1]),zero),-1)
    left_q = torch.cat((points.new_full((n,1),math.cos(math.pi/12)),left_axis*math.sin(math.pi/12)),-1)
    right_q = torch.cat((points.new_full((n,1),math.cos(math.pi/12)),right_axis*math.sin(math.pi/12)),-1)
    extras = (lean_reverse,_quat_multiply(left_q,nominal_q),_quat_multiply(right_q,nominal_q),_quat_multiply(left_q,reverse_q))
    for slot,extra in zip((2,3,4,5),extras):
        refill = top & sensitive
        q[:,slot] = torch.where(refill[:,None],extra,q[:,slot])
        allowed[:,slot] |= refill
    from gr00t.rl.pick.grasp_rules import _euler_xyz_quat
    body_forward = _quat_rotate(base,points.new_tensor([1,0,0]))
    support_yaw = torch.atan2(body_forward[:,1],body_forward[:,0])
    support_roll = points.new_tensor([90.,-90.,0.,-90.])*(math.pi/180)
    support_pitch = points.new_tensor([15.,0.,30.,15.])*(math.pi/180)
    support_angles = torch.stack((support_roll[None].expand(n,-1),support_pitch[None].expand(n,-1),support_yaw[:,None].expand(-1,4)),-1)
    support_q = _euler_xyz_quat(support_angles)
    fill = (~top)&sensitive
    q[:,2:6] = torch.where(fill[:,None,None],support_q,q[:,2:6])
    allowed[:,2:6] |= fill[:,None]
    owner = torch.arange(n, device=points.device).repeat_interleave(ORIENTATION_CHOICES)
    flat_state = select_state(state, owner)
    from gr00t.rl.pick.reference_placement import target_volume_centers
    target_centers = target_volume_centers(points, mask, state['object_state'])
    p, placement = insertion_start(flat_state, points[owner], mask[owner], q.flatten(0, 1),
                            standoff, collision, preview_mask=top[owner], target_center=target_centers[owner],
                            obstacle_geometry=geometry.select(owner) if hasattr(geometry, 'rays') else None,
                            basket=getattr(geometry, 'basket_model', None) if basket else None,
                            target_geometry=target_geometry.select(owner) if target_geometry is not None else None)
    preview_found = placement.get('endpoint_preview_found',
                                  torch.ones(len(owner), device=points.device, dtype=torch.bool))
    allowed &= preview_found.reshape(n, ORIENTATION_CHOICES)
    if diagnostics is not None:
        diagnostics['pregrasp_candidate_endpoint_preview_found'] = (
            preview_found.reshape(n, ORIENTATION_CHOICES, 1)
            .expand(-1, -1, PLACEMENT_CHOICES).flatten(1, 2))
    p = p.reshape(n, ORIENTATION_CHOICES, 3)
    p[..., 2] = torch.maximum(p[..., 2], ground[:, None] + .30)
    if diagnostics is not None:
        for source_key, target_key in (
            ('reference_centering_shift_world_m', 'pregrasp_reference_centering_shift_world_m'),
            ('start_wall_adjustment_world_m', 'pregrasp_start_wall_adjustment_world_m')):
            if source_key in placement:
                diagnostics[target_key] = placement[source_key].reshape(n, ORIENTATION_CHOICES, 3)
        for key in ('start_plane_side_gaps_m', 'start_prism_normal_interval_m', 'start_plane_shift_interval_m',
                    'start_plane_side_conflict'):
            if key in placement:
                value = placement[key]
                diagnostics['pregrasp_' + key] = value.reshape(n, ORIENTATION_CHOICES, *value.shape[1:])
    from gr00t.rl.pick.insertion import nominal_insertion_direction
    axis = nominal_insertion_direction(q.flatten(0, 1)).reshape(n, ORIENTATION_CHOICES, 3)
    # Put the axial budget where the arm is mounted, rather than applying
    # fixed centimetre offsets to a low nominal pose. Projection changes only
    # the distance along each permitted straight insertion line.
    from gr00t.rl.utils.b2z1_asset import read_arm_mount
    from gr00t.rl.robot_control.kinematics import _ARM_JOINT_ORIGINS
    mount = points.new_tensor(read_arm_mount()[0])
    mount = mount + points.new_tensor(_ARM_JOINT_ORIGINS[:2]).sum(0)
    shoulder = state['root_states'][:, :3] + _quat_rotate(state['root_states'][:, 3:7], mount)
    withdrawal = ((p - shoulder[:, None]) * axis).sum(-1).clamp_min(0)
    middle = p - axis * withdrawal[..., None] / 2
    far = p - axis * withdrawal[..., None]
    # Vary the grip location along the jaw width, never along the closing
    # direction. Object-long-axis offsets can otherwise destroy equal margins
    # for direction-insensitive objects whose wrist roll is free.
    closing = _quat_rotate(q, points.new_tensor([0, 0, 1]))
    width = torch.linalg.cross(axis, closing)
    width = width / width.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    from gr00t.rl.pick.grip_region import grip_width_interval, intersect_height
    lower, upper, centering_weight = grip_width_interval(points, mask, state['object_state'], p, q, width)
    if not basket and collision is not None and bool((~top).any()):
        from gr00t.rl.pick.side_support import lowest_gripper_offset, SIDE_SUPPORT_MARGIN_M
        support_z = state.get('support_z')
        if support_z is None:
            rotated = _quat_rotate(state['object_state'][:,None,3:7],points)
            support_z = state['object_state'][:,2]+rotated[...,2].masked_fill(~mask,torch.inf).amin(-1)
        required = support_z[:,None]+SIDE_SUPPORT_MARGIN_M-lowest_gripper_offset(q)
        lower, upper = intersect_height(lower, upper, p, width, required, (~top)[:,None])
    lower, upper = intersect_height(lower, upper, p, width, ground[:,None]+.30,
                                    torch.ones_like(lower,dtype=torch.bool))
    region_found = torch.isfinite(lower) & torch.isfinite(upper) & (lower<=upper+1e-6)
    lo = torch.where(region_found, lower, 0.)
    hi = torch.where(region_found, torch.maximum(upper,lower), 0.)
    center_shift = torch.maximum(torch.minimum(torch.zeros_like(lo),hi),lo)
    centered = p+width*center_shift[...,None]
    centered_middle = middle+width*center_shift[...,None]
    centered_far = far+width*center_shift[...,None]
    candidates = torch.stack((centered,centered_middle,centered_far,
                              middle+width*lo[...,None],middle+width*hi[...,None]),2)
    candidates[...,2] = torch.maximum(candidates[...,2],ground[:,None,None]+.30)
    # Preserve the nominal placement and its wall adjustment. Width/height
    # variants do not acquire a new mandatory C-to-G' centering constraint.
    final_height_allowed = candidates[..., 2] >= ground[:, None, None] + .30 - 1e-6
    if not basket and collision is not None and bool((~top).any()):
        final_height_allowed &= top[:, None, None] | (candidates[..., 2] >= required[..., None] - 1e-6)
    if diagnostics is not None:
        diagnostics['pregrasp_candidate_final_height_allowed'] = final_height_allowed.flatten(1, 2)
    # Each constructed side line gets its own endpoint check after its
    # transverse position has been chosen from the feasible interval.
    direction_allowed = torch.ones_like(allowed)
    direction_allowed[:,:8] = ~sensitive[:,None] | sensitive_allowed[:,:8]
    direction_allowed[:,2:6] |= ((~top)&sensitive)[:,None]
    direction_allowed = torch.where(top[:,None],allowed,direction_allowed)
    side_found = preview_found.reshape(n,ORIENTATION_CHOICES,1).expand(-1,-1,PLACEMENT_CHOICES).clone()
    active = torch.where(((~top)[:,None,None] & region_found[:,:,None]
                         & direction_allowed[:,:,None] & final_height_allowed).flatten())[0]
    if target_geometry is not None and collision is not None and bool((~top).any()):
        from gr00t.rl.pick.straight_insertion import insertion_endpoint
        side_found[~top] = False
        if len(active):
            owner_side = active//CANDIDATE_COUNT
            local = select_state(state,owner_side)
            local['ee_pos'] = candidates.flatten(0,2)[active]
            local['ee_orn'] = q[:,:,None].expand(-1,-1,PLACEMENT_CHOICES,-1).flatten(0,2)[active]
            local['insertion_axis_world'] = axis[:,:,None].expand(-1,-1,PLACEMENT_CHOICES,-1).flatten(0,2)[active]
            rotated = _quat_rotate(local['object_state'][:,None,3:7],points[owner_side])
            local['support_z'] = local['object_state'][:,2]+rotated[...,2].masked_fill(~mask[owner_side],torch.inf).amin(-1)
            _, detail = insertion_endpoint(local,collision=collision,target_geometry=target_geometry.select(owner_side))
            side_found.flatten()[active] = detail['endpoint_found']
    allowed = direction_allowed[:,:,None] & region_found[:,:,None] & side_found & final_height_allowed
    if diagnostics is not None:
        diagnostics['pregrasp_candidate_grip_center_cost_m'] = (torch.stack((center_shift,center_shift,center_shift,lo,hi),-1).abs()*centering_weight[...,None]).flatten(1,2)
        diagnostics['pregrasp_candidate_grip_region_found'] = region_found[:,:,None].expand(-1,-1,PLACEMENT_CHOICES).flatten(1,2)
        diagnostics['pregrasp_candidate_grip_shift_lower_m'] = lower
        diagnostics['pregrasp_candidate_grip_shift_upper_m'] = upper
        diagnostics['pregrasp_candidate_endpoint_preview_found'] = side_found.flatten(1,2)
    candidates = candidates.flatten(1, 2)
    orientations = q[:, :, None].expand(-1, -1, PLACEMENT_CHOICES, -1).flatten(1, 2)
    allowed = allowed.reshape(n, CANDIDATE_COUNT)
    return candidates, orientations, allowed


@planning_precision
def search_pregrasp(state, points, mask, ground, nominal_q, profile, limits, collision,
                    geometry, dt, *, capacity=4096, standoff=.08, basket=False, target_geometry=None):
    candidate_diagnostics = {}
    candidates, orientations, allowed = pose_candidates(
        state, points, mask, ground, nominal_q, profile, collision, geometry, standoff,
        basket=basket, target_geometry=target_geometry, diagnostics=candidate_diagnostics)
    result = solve_pose_grid(candidates, orientations,
        state['root_states'], state['arm_joint_positions'], limits,
        query_mask=allowed, deduplicate_requests=True)
    if result is None:
        # An empty admissible bank is a normal planning failure, not an IK
        # result to dereference. Continue through the usual failed-route path.
        from types import SimpleNamespace
        invalid = candidates.new_full(candidates.shape, torch.inf)
        result = SimpleNamespace(position_error=invalid, orientation_error=invalid,
            arm_joint_positions=state['arm_joint_positions'][:,None].expand(-1,CANDIDATE_COUNT,-1))
    error = result.position_error.norm(dim=-1)
    angle = result.orientation_error.norm(dim=-1)
    joints = result.arm_joint_positions
    margin = torch.minimum(joints-limits[:, 0], limits[:, 1]-joints).amin(-1)
    clearance = collision.gripper_clearance(geometry, candidates, orientations,
        query_mask=allowed, maximum_distance_m=GRASP_CLEARANCE_M+.0001) if getattr(geometry, 'supports_query_mask', False) else collision.gripper_clearance(geometry, candidates, orientations, maximum_distance_m=GRASP_CLEARANCE_M+.0001)
    feasible = allowed & torch.isfinite(error) & (error <= PLANNING_POSITION_TOLERANCE_M) & (angle <= 1e-4) & (margin >= 0) & (clearance >= GRASP_CLEARANCE_M)
    travel = (joints-state['arm_joint_positions'][:, None]).norm(dim=-1)
    rotation = 2*(orientations*nominal_q[:, None]).sum(-1).abs().clamp_max(1).acos()
    cost = ((candidates-candidates[:, :1]).norm(dim=-1)+.06*rotation+.015*travel
            +(.035-margin).clamp_min(0)
            +candidate_diagnostics.get('pregrasp_candidate_grip_center_cost_m',0)).masked_fill(~feasible, torch.inf)
    # Four different wrist choices plus two remaining placements: preserve
    # orientation coverage without dropping the alternatives of a single wrist.
    shape_cost = cost.reshape(len(points), ORIENTATION_CHOICES, PLACEMENT_CHOICES)
    best_cost, placement = shape_cost.min(-1)
    diverse = best_cost.topk(4, largest=False).indices
    first = diverse*PLACEMENT_CHOICES+placement.gather(1,diverse)
    remaining = cost.clone().scatter(1,first,torch.inf)
    extra = remaining.topk(2,largest=False).indices
    choice = torch.cat((first,extra),1)
    rank_cost = cost.gather(1, choice)
    owner = torch.arange(len(points), device=points.device).repeat_interleave(ROUTE_CHOICES)
    choice_flat = choice.flatten()
    end = candidates[owner, choice_flat]
    end_q = orientations[owner, choice_flat]
    local = select_state(state, owner)
    scene = geometry.select(owner)
    # Do not route unreachable placeholders; only the feasible bank entries
    # participate. All environments and alternatives still share one dispatch.
    pending = torch.where(torch.isfinite(rank_cost.flatten()))[0]
    path = (state['ee_pos'][owner, None].expand(-1, capacity, -1).clone(),
            state['ee_orn'][owner, None].expand(-1, capacity, -1).clone(),
            torch.ones(len(owner), device=points.device, dtype=torch.long))
    valid = torch.zeros(len(owner), device=points.device, dtype=torch.bool)
    if len(pending):
        routed_state = select_state(local, pending)
        p, q, _, route_found = plan_ee_path(
            routed_state, end[pending], end_q[pending], limits, collision,
            scene.select(pending))
        routed_path, fits = retime_grasp_approach_batch(p, q, end[pending], dt,
            capacity=capacity, transit_speed_m_s=.15, capture_speed_m_s=.15)
        route_found &= fits
        for target, value in zip(path, routed_path):
            target[pending] = value
        rows = torch.where(route_found)[0]
        if len(rows):
            checked, _ = validate_pick_pose_path(
                routed_path[0][rows], routed_path[1][rows], routed_path[2][rows],
                routed_state['root_states'][rows], routed_state['arm_joint_positions'][rows],
                limits, start_residual_fade_m=.05)
            valid[pending[rows]] = checked
    valid = valid.reshape(len(points), ROUTE_CHOICES)
    selected = rank_cost.masked_fill(~valid, torch.inf).argmin(-1)
    found = valid.any(-1)
    flat = torch.arange(len(points), device=points.device)*ROUTE_CHOICES+selected
    chosen = choice.gather(1, selected[:, None])[:, 0]
    from gr00t.rl.data_collection.planning import record_search
    record_search(parameters={"position_world_m": candidates, "orientation_world_wxyz": orientations},
                  checks={"allowed": allowed, "reachable": feasible},
                  constraints={"position_error_m": {"op": "<=", "value": PLANNING_POSITION_TOLERANCE_M},
                               "orientation_error": {"op": "<=", "value": 1e-4},
                               "joint_margin_rad": {"op": ">=", "value": 0.0},
                               "clearance_m": {"op": ">=", "value": GRASP_CLEARANCE_M}},
                  scores={"selection_cost": cost, "position_error_m": error, "orientation_error": angle,
                          "joint_margin_rad": margin, "clearance_m": clearance},
                  selected_index=torch.where(found, chosen, -1),
                  policy="contact_region_support_intersection_bank_135")
    record_search(parameters={"position_world_m": end.reshape(len(points), ROUTE_CHOICES, 3)},
                  candidate_ids=choice, checks={"route_valid": valid},
                  evaluated={"route_valid": torch.isfinite(rank_cost)},
                  scores={"selection_cost": rank_cost}, selected_index=torch.where(found, selected, -1),
                  policy="four_orientation_diverse_plus_two_lowest_cost_then_minimum_valid_cost")
    endpoint = candidates[torch.arange(len(points),device=points.device), chosen]
    endpoint_q = orientations[torch.arange(len(points),device=points.device), chosen]
    selected_path = tuple(value[flat] for value in path)
    w, x, y, z = endpoint_q.unbind(-1)
    rpy = torch.stack((torch.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                       torch.asin((2*(w*y-z*x)).clamp(-1,1)),
                       torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))), -1)
    return selected_path, dict(
        **candidate_diagnostics,
        nominal_pregrasp_position_world_m=candidates[:, 0],
        pregrasp_position_world_m=endpoint,
        pregrasp_orientation_world_wxyz=endpoint_q,
        target_ee_rpy_rad=rpy, ee_roll_rad=rpy[:,0], ee_pitch_rad=rpy[:,1], ee_yaw_rad=rpy[:,2],
        lateral_placement_world_m=endpoint,
        pregrasp_orientation_option=chosen//PLACEMENT_CHOICES,
        pregrasp_placement_option=chosen%PLACEMENT_CHOICES,
        pregrasp_position_search_found=feasible.any(-1),
        transit_collision_free_route_found=found,
        pregrasp_candidate_reachable=feasible,
        pregrasp_candidate_position_error_m=error,
        pregrasp_candidate_joint_margin_rad=margin,
        pregrasp_candidate_clearance_m=clearance,
        pregrasp_candidate_count=torch.full_like(chosen,CANDIDATE_COUNT),
        pregrasp_route_candidates=choice,
        pregrasp_route_valid=valid,
        pregrasp_selected_candidate=torch.where(found,chosen,-1),
        pregrasp_position_adjustment_m=endpoint-candidates[:,0],
        pregrasp_orientation_adjustment_rad=rotation.gather(1,chosen[:,None])[:,0],
        selection_policy='contact_region_support_intersection_bank_135')
