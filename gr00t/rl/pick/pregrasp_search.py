"""Bounded pose search for a reachable, collision-checked insertion start."""
import math
import torch
from gr00t.rl.auto_open.motion_math import _quat_multiply
from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.auto_open.pose_planning import solve_pose_grid, PLANNING_POSITION_TOLERANCE_M
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
from gr00t.rl.pick.planning import retime_grasp_approach_batch
from gr00t.rl.pick.pregrasp_path import plan_pregrasp_path
from gr00t.rl.pick.straight_insertion import insertion_start
from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path

CANDIDATE_COUNT = 135
ORIENTATION_CHOICES = 27
PLACEMENT_CHOICES = 5
ROUTE_CHOICES = 6
TILT_RAD = math.radians(15)


def select_state(state, rows):
    return {k: v[rows] for k, v in state.items()}


def pose_candidates(state, points, mask, ground, nominal_q, profile, collision, geometry,
                    standoff, *, basket=False):
    """27 wrist choices x 5 bounded placements; no Cartesian-product explosion.

    Preserve the exact nominal pose as candidate zero. Heading alternatives are
    useful for round side grasps; face/width-sensitive shapes retain equivalent
    face pairs. Perturbations of grip location scale with the actual object.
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
    q = torch.cat((heading_q, tilted, rolled), 1)
    owner = torch.arange(n, device=points.device).repeat_interleave(ORIENTATION_CHOICES)
    flat_state = select_state(state, owner)
    p, _ = insertion_start(flat_state, points[owner], mask[owner], q.flatten(0, 1),
                            standoff, collision,
                            basket=getattr(geometry, 'basket_model', None) if basket else None)
    p = p.reshape(n, ORIENTATION_CHOICES, 3)
    p[..., 2] = torch.maximum(p[..., 2], ground[:, None] + .30)
    from gr00t.rl.pick.insertion import nominal_insertion_direction
    axis = nominal_insertion_direction(q.flatten(0, 1)).reshape(n, ORIENTATION_CHOICES, 3)
    # Put the axial budget where the arm is mounted, rather than applying
    # fixed centimetre offsets to a low nominal pose. Projection changes only
    # the distance along each permitted straight insertion line.
    from gr00t.rl.utils.b2z1_asset import read_arm_mount
    from gr00t.rl.envs.door.b2z1_reset_geometry import _ARM_JOINT_ORIGINS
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
    world_points = _quat_rotate(state['object_state'][:, None, 3:7], points)
    projected = torch.einsum('npi,nji->njp', world_points, width)
    extent = (projected.masked_fill(~mask[:, None], -torch.inf).amax(-1)
              - projected.masked_fill(~mask[:, None], torch.inf).amin(-1))
    shift = width * (.20 * extent[..., None])
    # Truncate a downward location variation along the SAME width direction
    # at the height floor; clamping world Z alone would spoil the margins.
    room = (middle[..., 2] - ground[:, None] - .30).clamp_min(0)
    positive_scale = torch.where(shift[..., 2] < 0,
        (room / (-shift[..., 2]).clamp_min(1e-9)).clamp_max(1), 1.)
    negative_scale = torch.where(shift[..., 2] > 0,
        (room / shift[..., 2].clamp_min(1e-9)).clamp_max(1), 1.)
    candidates = torch.stack((p, middle, far,
                              middle + shift * positive_scale[..., None],
                              middle - shift * negative_scale[..., None]), 2)
    candidates[..., 2] = torch.maximum(candidates[..., 2], ground[:, None, None] + .30)
    candidates = candidates.flatten(1, 2)
    orientations = q[:, :, None].expand(-1, -1, PLACEMENT_CHOICES, -1).flatten(1, 2)
    allowed = allowed[:, :, None].expand(-1, -1, PLACEMENT_CHOICES).reshape(n, CANDIDATE_COUNT)
    return candidates, orientations, allowed


def search_pregrasp(state, points, mask, ground, nominal_q, profile, limits, collision,
                    geometry, dt, *, capacity=4096, standoff=.08, basket=False):
    candidates, orientations, allowed = pose_candidates(
        state, points, mask, ground, nominal_q, profile, collision, geometry, standoff,
        basket=basket)
    result = solve_pose_grid(candidates.double(), orientations.double(),
        state['root_states'].double(), state['arm_joint_positions'].double(), limits.double(),
        query_mask=allowed, deduplicate_requests=True)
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
            +(.035-margin).clamp_min(0)).masked_fill(~feasible, torch.inf)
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
        p, q, count, route_found, _ = plan_pregrasp_path(
            routed_state, end[pending], end_q[pending], limits, collision,
            scene.select(pending), require_reachability=True)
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
    endpoint = candidates[torch.arange(len(points),device=points.device), chosen]
    endpoint_q = orientations[torch.arange(len(points),device=points.device), chosen]
    selected_path = tuple(value[flat] for value in path)
    w, x, y, z = endpoint_q.unbind(-1)
    rpy = torch.stack((torch.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),
                       torch.asin((2*(w*y-z*x)).clamp(-1,1)),
                       torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))), -1)
    return selected_path, dict(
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
        selection_policy='uniform_tilt_ring_balanced_width_bank_135_and_reachable_roadmap')
