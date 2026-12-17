"""Bounded pose search for a reachable, collision-checked insertion start."""
import math
import torch

from gr00t.rl.robot_control.precision import planning_precision
from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.pose_planning import solve_pose_grid, PLANNING_POSITION_TOLERANCE_M
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
from gr00t.rl.pick.grasp_size import GRASP_WIDTH_MAX_M, GRASP_WIDTH_MIN_M
from gr00t.rl.pick.grasp_rules import DIRECTION_MIN_WIDTH_TOLERANCE_M
from gr00t.rl.pick.planning import retime_grasp_approach_batch
from gr00t.rl.robot_control.motion_planning import plan_ee_path
from gr00t.rl.pick.straight_insertion import plane_side_placement
from gr00t.rl.pick.grasp_sampling import SAMPLE_COUNT
from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path

CANDIDATE_COUNT = SAMPLE_COUNT
ROUTE_CHOICES = 12
SIDE_QUERY_POINT_BUDGET = 6_000_000
COST_NUMERICAL_TIE_M = 1e-9
# Single-side +10mm clearance below 30mm offsets 10deg or 25mm centering.
NORMAL_CENTERING_WEIGHT = 0.4
SIDE_CLEARANCE_WEIGHT = 1.0
WRIST_ANGLE_WEIGHT = 1.0
SIDE_CLEARANCE_REWARD_CAP_M = .030
# Convert radians into metres: one degree corresponds to one millimetre.
WRIST_ANGLE_PENALTY_M_PER_RAD = .001 * 180 / math.pi


def side_clearance_deficit(side_gaps):
    """Sum the two deficits to 30mm; larger clearances have zero extra value."""
    return (SIDE_CLEARANCE_REWARD_CAP_M-side_gaps.clamp(0,SIDE_CLEARANCE_REWARD_CAP_M)).sum(-1)


def grasp_geometry_cost(candidates, orientations, target_centers, side_gaps):
    """Measure absolute plane-normal centering and capped side-clearance cost.

    Centering measures only distance from the target center to the AFC plane.
    In-plane wall avoidance and axial standoff are not off-center placement.
    Both terms are metres; each side saturates independently at 30mm.
    """
    from gr00t.rl.pick.reference_placement import _open_fingertips
    from gr00t.rl.pick.insertion import nominal_insertion_direction
    tips = _open_fingertips().to(candidates)
    centers = candidates + _quat_rotate(orientations, tips.mean(0))
    axes = nominal_insertion_direction(orientations.flatten(0, 1)).reshape_as(candidates)
    displacement = centers - target_centers[:, None]
    af = _quat_rotate(orientations, tips[1] - tips[0])
    normal = torch.linalg.cross(axes, af)
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    center_error = (displacement * normal).sum(-1).abs()
    deficit = side_clearance_deficit(side_gaps)
    return center_error + deficit, center_error, deficit


def wrist_deviation(orientations, nominal_q):
    """Shortest full wrist rotation from nominal; avoid gratuitous flips too."""
    inverse = nominal_q.clone()
    inverse[:, 1:] *= -1
    relative = _quat_multiply(orientations, inverse[:, None])
    return 2*torch.atan2(relative[..., 1:].norm(dim=-1), relative[..., 0].abs())


def pregrasp_selection_cost(placement_cost, side_deficit, feasible, rotation):
    """Score absolute centering, clearance and rotation across all candidates."""
    penalty = rotation*WRIST_ANGLE_PENALTY_M_PER_RAD*WRIST_ANGLE_WEIGHT
    center_penalty, side_penalty = placement_score_terms(placement_cost, side_deficit)
    cost = center_penalty + side_penalty + penalty
    return cost.masked_fill(~feasible | ~torch.isfinite(cost), torch.inf), penalty


def placement_score_terms(placement_cost, side_deficit):
    """Weighted absolute geometry terms in metres, never group-normalized."""
    center_error = (placement_cost-side_deficit).clamp_min(0.)
    return center_error*NORMAL_CENTERING_WEIGHT,side_deficit*SIDE_CLEARANCE_WEIGHT


def pregrasp_route_cost(choice,valid,placement_cost,side_deficit,angle_penalty):
    """Use the exact candidate score after masking routes that failed."""
    center,side=placement_score_terms(placement_cost,side_deficit)
    cost=(center+side+angle_penalty).gather(1,choice)
    return cost.masked_fill(~valid|~torch.isfinite(cost),torch.inf)


def axial_object_gap(candidates, orientations, axes, world_points, mask):
    """Signed insertion-axis gap from the leading A/F tip to target hull."""
    from gr00t.rl.pick.reference_placement import _open_fingertips
    tips = _open_fingertips().to(candidates)
    tip_projection = torch.stack([
        (_quat_rotate(orientations, tip)*axes).sum(-1) for tip in tips
    ], -1).amax(-1)
    target_projection = torch.einsum('npi,nci->ncp', world_points, axes)
    near = target_projection.masked_fill(~mask[:,None], torch.inf).amin(-1)
    return near-(candidates*axes).sum(-1)-tip_projection


def pregrasp_candidate_order(cost, axial_gap):
    """Keep hard-invalid costs last; ties prefer the shortest safe insertion."""
    order = torch.argsort(axial_gap,dim=-1,stable=True)
    key = torch.round(cost/COST_NUMERICAL_TIE_M)
    return order.gather(1,torch.argsort(key.gather(1,order),dim=-1,stable=True))


def select_state(state, rows):
    return {k: v[rows] for k, v in state.items()}


def physical_side_constraints(detail):
    """Conservative target-band compatibility, not an exact hand collision test."""
    gaps=detail['start_plane_side_gaps_m']
    edges=detail['start_plane_side_object_edge_m']
    tips=detail['start_plane_tip_coordinates_m']
    lower=edges[...,0]-gaps[...,0]+GRASP_CLEARANCE_M-tips.amin(-1)
    upper=edges[...,1]+gaps[...,1]-GRASP_CLEARANCE_M-tips.amax(-1)
    return (lower>1e-6)|(upper<-1e-6),torch.stack((lower,upper),-1)


def candidate_side_placement(state, points, mask, candidates, orientations, axes,
                             allowed, geometry, basket_model, diagnostics):
    """Validate sampled placements without moving them; bound query memory."""
    n, count = allowed.shape
    conflict = torch.zeros(n*count, device=points.device, dtype=torch.bool)
    fields = {}
    if diagnostics is not None:
        # Empty banks still participate in the per-object report merge.
        # False means untested; NaN preserves the absence of a measurement.
        diagnostics['pregrasp_candidate_side_evaluated'] = allowed.clone()
        diagnostics['pregrasp_candidate_side_conflict'] = conflict.reshape(n, count)
        for key, width in (('start_plane_side_gaps_m', 2),
                           ('start_plane_shift_interval_m', 2),
                           ('start_wall_adjustment_world_m', 3),
                           ('start_prism_axial_interval_m', 2)):
            fields[key] = candidates.new_full((n*count, width), torch.nan)
            diagnostics['pregrasp_candidate_' + key] = fields[key].reshape(n, count, width)
    active = torch.where(allowed.flatten())[0]
    if not len(active):
        return candidates, allowed
    from gr00t.rl.pick.grasp_band import target_edges
    topology = target_edges(points, mask)
    world = _quat_rotate(state['object_state'][:, None, 3:7], points) + state['object_state'][:, None, :3]
    flat = candidates.flatten(0, 1)
    turns, directions = orientations.flatten(0, 1), axes.flatten(0, 1)
    chunk = max(1, SIDE_QUERY_POINT_BUDGET // max(1, points.shape[1]))
    for begin in range(0, len(active), chunk):
        ids = active[begin:begin+chunk]
        owner = ids // count
        _, detail = plane_side_placement(
            select_state(state, owner), world_points=world[owner], points=points[owner],
            target_topology=tuple(e[owner] for e in topology),
            mask=mask[owner], q=turns[ids], start=flat[ids], axis=directions[ids],
            basket=basket_model,
            obstacle_geometry=geometry.select(owner))
        # A suggested displacement is a failed constraint, never a repair.
        # The half-gap placement is a preference, not a hard collision test.
        # This target-band prism is a conservative admission condition.
        # Rejection does not prove an actual hand collision or physical no-solution.
        # Full-hand clearance and route checks are independent hard gates.
        bad,physical_interval=physical_side_constraints(detail)
        detail['start_plane_shift_interval_m']=physical_interval
        conflict[ids] = bad
        if diagnostics is not None:
            for key in ('start_plane_side_gaps_m', 'start_plane_shift_interval_m',
                        'start_wall_adjustment_world_m', 'start_prism_axial_interval_m'):
                value = detail[key]
                if key == 'start_wall_adjustment_world_m':
                    value = torch.zeros_like(value)  # No displacement was applied.
                fields[key][ids] = value
    return candidates, allowed & ~conflict.reshape(n, count)


@planning_precision
def pose_candidates(state, points, mask, ground, nominal_q, profile, collision, geometry,
                    *, basket=False, target_geometry=None, diagnostics=None,
                    placement_geometry=None, joint_limits=None):
    """Nested four-dimensional sparse bank about the default surface frame."""
    from gr00t.rl.pick.grasp_sampling import (uniform_pose_grid, grasp_bases, grid_orientations,
        surface_base_frames, nearest_aligned_positions, raise_top_candidate_bank, MIN_RETREAT_M)
    from gr00t.rl.pick.reference_placement import target_volume_centers
    n = len(points)
    top = profile['top_allowed']
    grid = uniform_pose_grid(points)
    if len(grid) != CANDIDATE_COUNT:
        raise ValueError('Candidate count must match the complete four-dimensional grid')
    centers = target_volume_centers(points,mask,state['object_state'])
    bases,base_count = grasp_bases(state,nominal_q,profile,target_centers=centers)
    origins,frames,origin_found = surface_base_frames(state,points,mask,bases,centers,target_geometry)
    from gr00t.rl.pick.grasp_sampling import sampling_base_indices
    faces=sampling_base_indices(points)[None].expand(n,-1)
    row=torch.arange(n,device=points.device)[:,None]
    local_origins=origins[row,faces]
    local_frames=frames[row,faces]
    q=grid_orientations(bases[row,faces],local_frames,grid)
    world = _quat_rotate(state['object_state'][:,None,3:7],points)+state['object_state'][:,None,:3]
    from gr00t.rl.pick.grasp_sampling import base_z_references
    side_geometry = geometry if placement_geometry is None else placement_geometry
    basket_model = getattr(geometry,'basket_model',None) if basket else None
    base_valid = origin_found & (torch.arange(bases.shape[1],device=points.device)[None] < base_count[:,None])
    z_reference, z_conflict, z_evaluated = base_z_references(
        state,world,mask,origins,frames,bases,centers,base_valid,
        side_geometry,basket_model,SIDE_QUERY_POINT_BUDGET)
    alignment_reference = centers[:,None] + frames[...,2]*z_reference[...,None]
    local_alignment_reference = alignment_reference[row,faces]
    if diagnostics is not None:
        diagnostics['pregrasp_base_z_reference_m'] = z_reference
        diagnostics['pregrasp_base_z_reference_conflict'] = z_conflict
        diagnostics['pregrasp_base_z_reference_evaluated'] = z_evaluated
        diagnostics['pregrasp_alignment_reference_world_m'] = local_alignment_reference
    required = (ground[:,None]+.30).expand(n,CANDIDATE_COUNT)
    if not basket and collision is not None and bool((~top).any()):
        from gr00t.rl.pick.side_support import lowest_gripper_offset, SIDE_SUPPORT_MARGIN_M
        support_z = state.get('support_z')
        if support_z is None:
            support_z = world[...,2].masked_fill(~mask,torch.inf).amin(-1)
        side_height = support_z[:,None]+SIDE_SUPPORT_MARGIN_M-lowest_gripper_offset(q)
        required = torch.where(top[:,None],required,torch.maximum(required,side_height))
    # Determine the common low-top bank raise from canonical y=0 probes.
    # Top frame y/z vectors are horizontal, so this height is independent of y.
    probe_grid=grid.clone();probe_grid[:,0]=0
    probe,axes,probe_valid,prototype=nearest_aligned_positions(
        local_origins,local_frames,local_alignment_reference,q,world,mask,
        torch.full_like(required,-torch.inf),probe_grid)
    admitted=origin_found.gather(1,faces)&(faces<base_count[:,None])
    probe_valid &= admitted
    _,bank_height_shift=raise_top_candidate_bank(probe,probe_valid,top,ground)
    from gr00t.rl.pick.reference_placement import _open_fingertips
    from gr00t.rl.pick.grip_region import grip_width_interval
    from gr00t.rl.pick.grasp_sampling import intersect_sample_interval,NORMAL_OFFSET_LIMIT_M
    from gr00t.rl.pick.grasp_domains import project_affine_y_interval,sample_y_interval
    from gr00t.rl.robot_control.axial_pose_planning import intersect_reach_domain,solve_axial_coordinates,robot_reach_bound
    tips=_open_fingertips().to(points)
    af=_quat_rotate(q,tips[1]-tips[0])
    e=af-(af*axes).sum(-1,keepdim=True)*axes
    e=e/e.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    by,bz=local_frames[...,1],local_frames[...,2]
    denominator=(bz*e).sum(-1)
    safe=torch.where(denominator.abs()>1e-8,denominator,torch.ones_like(denominator))
    y_vector=by-bz*((by*e).sum(-1)/safe)[...,None]
    retreat=prototype['pregrasp_axial_retreat_vector_world']
    zero_before=prototype['pregrasp_axial_intercept_world_m']
    zero=zero_before.clone();zero[...,2]+=bank_height_shift[:,None]
    width=torch.linalg.cross(axes,af)
    width=width/width.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    grip_lo,grip_hi=grip_width_interval(points,mask,state['object_state'],zero,q,width)
    gap_before=axial_object_gap(zero_before,q,axes,world,mask)
    gap_after=axial_object_gap(zero,q,axes,world,mask)
    gap_y=-(y_vector*axes).sum(-1);gap_r=(retreat*axes).sum(-1)
    width_y=(y_vector*width).sum(-1);width_r=-(retreat*width).sum(-1)
    gap_normal=torch.stack((gap_y,gap_r),-1)
    width_normal=torch.stack((width_y,width_r),-1)
    nonnegative=torch.stack((torch.zeros_like(gap_r),torch.ones_like(gap_r)),-1)
    height_normal=torch.stack((y_vector[...,2],-retreat[...,2]),-1)
    normals=torch.stack((nonnegative,gap_normal,gap_normal,height_normal,width_normal,-width_normal),-2)
    bounds=torch.stack((torch.zeros_like(gap_r),MIN_RETREAT_M-gap_before,
        MIN_RETREAT_M-gap_after,required-zero[...,2],grip_lo,-grip_hi),-1)
    # Closing width is a pose-independent domain constraint, checked before IK.
    closing=_quat_rotate(q,points.new_tensor([0,0,1]))
    span=torch.einsum('npi,nji->njp',world,closing)
    size=span.masked_fill(~mask[:,None],-torch.inf).amax(-1)-span.masked_fill(~mask[:,None],torch.inf).amin(-1)
    width_valid=(size>=GRASP_WIDTH_MIN_M-DIRECTION_MIN_WIDTH_TOLERANCE_M-1e-6)&(size<=GRASP_WIDTH_MAX_M+1e-6)
    y_lower,y_upper,y_found=project_affine_y_interval(
        zero,y_vector,retreat,state['root_states'],normals,bounds,
        robot_reach_bound(),probe_valid&width_valid)
    y,unique=sample_y_interval(y_lower,y_upper,grid[:,0]/NORMAL_OFFSET_LIMIT_M)
    physical_grid=grid[None].expand(n,-1,-1).clone();physical_grid[...,0]=y
    # All placement coordinates are constructed after choosing y in its domain.
    _,axes,domain_valid,detail=nearest_aligned_positions(
        local_origins,local_frames,local_alignment_reference,q,world,mask,
        torch.full_like(required,-torch.inf),physical_grid)
    zero=detail['pregrasp_axial_intercept_world_m'].clone()
    zero[...,2]+=bank_height_shift[:,None]
    lo=detail['pregrasp_candidate_axial_sample_lower_m']
    hi=detail['pregrasp_candidate_axial_sample_upper_m']
    lo,hi=intersect_sample_interval(lo,hi,gap_after+gap_y*y,gap_r,MIN_RETREAT_M)
    lo,hi=intersect_sample_interval(lo,hi,zero[...,2],-retreat[...,2],required)
    lo,hi=intersect_sample_interval(lo,hi,width_y*y,width_r,grip_lo)
    lo,hi=intersect_sample_interval(lo,hi,-width_y*y,-width_r,-grip_hi)
    lo,hi,reach_valid=intersect_reach_domain(zero,retreat,lo,hi,state['root_states'])
    domain_valid &= admitted&y_found&unique&reach_valid&(lo<=hi)
    r=lo
    if joint_limits is not None:
        r,axial_detail=solve_axial_coordinates(zero,retreat,q,lo,hi,domain_valid,state,joint_limits)
        if diagnostics is not None:diagnostics.update(axial_detail)
    p=(zero-retreat*r[...,None]).masked_fill(~domain_valid[...,None],torch.nan)
    detail.update(pregrasp_axial_coordinate_m=r,
        pregrasp_candidate_axial_sample_lower_m=lo,
        pregrasp_candidate_axial_sample_upper_m=hi,
        pregrasp_axial_reach_domain_valid=reach_valid,
        pregrasp_axial_legal_intercept_world_m=zero,
        pregrasp_y_domain_lower_m=y_lower,pregrasp_y_domain_upper_m=y_upper,
        pregrasp_y_domain_found=y_found,
        pregrasp_y_domain_unique_node=unique)
    allowed = domain_valid & width_valid
    # Footprint checks and obstacle queries reject samples without moving them.
    lower,upper = grip_width_interval(points,mask,state['object_state'],p,q,width)
    region_found = torch.isfinite(lower) & torch.isfinite(upper) & (lower<=1e-6) & (upper>=-1e-6)
    placement_allowed = allowed & region_found
    if basket_model is not None or hasattr(side_geometry,'rays'):
        p,placement_allowed = candidate_side_placement(state,points,mask,p,q,axes,
            placement_allowed,side_geometry,basket_model,diagnostics)
    final_gap = axial_object_gap(p,q,axes,world,mask)
    gap_allowed = final_gap>=MIN_RETREAT_M-1e-6
    final_height_allowed = p[...,2]>=required-1e-6
    placement_allowed &= gap_allowed
    if diagnostics is not None:
        diagnostics.update(detail)
        diagnostics['pregrasp_bank_height_shift_m'] = bank_height_shift
        c = p+_quat_rotate(q,tips.mean(0))
        diagnostics['pregrasp_candidate_C_base_xyz_m'] = torch.einsum('nci,ncij->ncj',c-local_origins,local_frames)
        diagnostics['pregrasp_alignment_z_m']=diagnostics['pregrasp_candidate_C_base_xyz_m'][...,2]
        e=af-(af*axes).sum(-1,keepdim=True)*axes
        e=e/e.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        diagnostics['pregrasp_closing_alignment_error_m']=((centers[:,None]-c)*e).sum(-1)
        diagnostics['pregrasp_protocol_alignment_error_m']=((local_alignment_reference-c)*e).sum(-1)
        diagnostics['pregrasp_target_center_world_m'] = centers
        diagnostics['pregrasp_grid_y_rx_ry_rz'] = physical_grid
        diagnostics['pregrasp_normalized_y_index'] = (grid[:,0]/NORMAL_OFFSET_LIMIT_M)[None].expand(n,-1)
        from gr00t.rl.pick.grasp_sampling import sampling_shells
        diagnostics['pregrasp_sampling_shell']=sampling_shells(points)[None].expand(n,-1)
        diagnostics['pregrasp_candidate_base_index'] = faces
        diagnostics['pregrasp_search_bases_wxyz'] = bases
        diagnostics['pregrasp_search_base_count'] = base_count
        diagnostics['pregrasp_search_base_origins_m'] = origins
        diagnostics['pregrasp_search_base_axes_xyz'] = frames
        diagnostics['pregrasp_search_base_origin_found'] = origin_found
        diagnostics['pregrasp_candidate_position_domain_valid'] = domain_valid
        diagnostics['pregrasp_candidate_axial_gap_m'] = final_gap
        diagnostics['pregrasp_candidate_axial_gap_allowed'] = gap_allowed
        diagnostics['pregrasp_candidate_final_height_allowed'] = final_height_allowed
    # Check endpoints at surviving sampled positions; do not recenter them.
    side_found = domain_valid.clone()
    active = torch.where((placement_allowed & final_height_allowed).flatten())[0]
    if target_geometry is not None and collision is not None:
        from gr00t.rl.pick.straight_insertion import insertion_endpoint
        side_found[:] = False
        # Keep candidate expansion within the point-budgeted workspace.
        # Only geometry workspaces are chunked; target support is shared.
        support_z = world[...,2].masked_fill(~mask,torch.inf).amin(-1)
        chunk = max(1, SIDE_QUERY_POINT_BUDGET // max(1, points.shape[1]))
        for begin in range(0,len(active),chunk):
            selected = active[begin:begin+chunk]
            owner_side = selected//CANDIDATE_COUNT
            local = select_state(state,owner_side)
            local['ee_pos'] = p.flatten(0,1)[selected]
            local['ee_orn'] = q.flatten(0,1)[selected]
            local['insertion_axis_world'] = axes.flatten(0,1)[selected]
            local['support_z'] = support_z[owner_side]
            _, detail = insertion_endpoint(local,collision=collision,target_geometry=target_geometry.select(owner_side))
            side_found.flatten()[selected] = detail['endpoint_found']
    allowed = placement_allowed & side_found & final_height_allowed
    if diagnostics is not None:
        diagnostics['pregrasp_candidate_grip_region_found'] = region_found
        diagnostics['pregrasp_candidate_grip_shift_lower_m'] = lower
        diagnostics['pregrasp_candidate_grip_shift_upper_m'] = upper
        diagnostics['pregrasp_candidate_endpoint_preview_found'] = side_found
    return p, q, allowed


def route_pregrasp_bank(state, candidates, orientations, order, cost, axial,
                        placement_cost, side_deficit, angle_penalty, limits,
                        collision, geometry, dt, capacity):
    """Exhaust ranked feasible candidates in GPU batches only when needed.

    Successful environments leave the search. A route rejection is never proof
    that an untested endpoint has no route. Memory is bounded by one batch.
    """
    from gr00t.rl.robot_control.ee_planning import sampled_ee_contact_clear
    n,count=order.shape
    path=(state['ee_pos'][:,None].expand(-1,capacity,-1).clone(),
          state['ee_orn'][:,None].expand(-1,capacity,-1).clone(),
          torch.ones(n,device=order.device,dtype=torch.long))
    found=torch.zeros(n,device=order.device,dtype=torch.bool)
    chosen=order[:,0].clone()
    valid=torch.zeros_like(order,dtype=torch.bool)
    evaluated=valid.clone()
    all_cost=cost.new_full(order.shape,torch.inf)
    for begin in range(0,count,ROUTE_CHOICES):
        choice=order[:,begin:begin+ROUTE_CHOICES]
        ranks=cost.gather(1,choice)
        active=torch.where((~found[:,None]&torch.isfinite(ranks)).flatten())[0]
        if not len(active):
            break
        width=choice.shape[1]
        owner=active//width
        ids=choice.flatten()[active]
        evaluated[owner,begin+active%width]=True
        local=select_state(state,owner)
        scene=geometry.select(owner)
        end=candidates[owner,ids];turn=orientations[owner,ids]
        p,q,_,ok=plan_ee_path(local,end,turn,limits,collision,scene)
        routed,fits=retime_grasp_approach_batch(p,q,end,dt,capacity=capacity,
            transit_speed_m_s=.15,capture_speed_m_s=.15)
        ok &= fits & sampled_ee_contact_clear(collision,scene,*routed,dt,initial_state=local)
        live=torch.where(ok)[0]
        if len(live):
            checked,_=validate_pick_pose_path(routed[0][live],routed[1][live],routed[2][live],
                local['root_states'][live],local['arm_joint_positions'][live],limits,
                start_residual_fade_m=.05)
            ok[live]=checked
        valid[owner,begin+active%width]=ok
        batch_valid=valid[:,begin:begin+width]
        batch_cost=pregrasp_route_cost(choice,batch_valid,placement_cost,
            side_deficit,angle_penalty)
        all_cost[:,begin:begin+width]=batch_cost
        best=pregrasp_candidate_order(batch_cost,axial.gather(1,choice))[:,0]
        success=batch_valid.any(-1)
        # Map selected batch slot back to the compact routing dispatch.
        lookup=torch.full_like(choice,-1)
        lookup[owner,active%width]=torch.arange(len(active),device=order.device)
        rows=torch.where(success)[0]
        selected=lookup[rows,best[rows]]
        for target,value in zip(path,routed):target[rows]=value[selected]
        chosen[rows]=choice[rows,best[rows]]
        found |= success
    return path,chosen,found,valid,evaluated,all_cost


@planning_precision
def search_pregrasp(state, points, mask, ground, nominal_q, profile, limits, collision,
                    geometry, dt, *, capacity=4096, basket=False, target_geometry=None,
                    placement_geometry=None):
    candidate_diagnostics = {}
    candidates, orientations, allowed = pose_candidates(
        state, points, mask, ground, nominal_q, profile, collision, geometry,
        basket=basket, target_geometry=target_geometry, diagnostics=candidate_diagnostics,
        placement_geometry=placement_geometry,joint_limits=limits)
    result = solve_pose_grid(candidates, orientations,
        state['root_states'], state['arm_joint_positions'], limits,
        query_mask=allowed, deduplicate_requests=True)
    if result is None:
        # An empty admissible bank is a normal planning failure, not an IK
        # result to dereference. Continue through the usual failed-route path.
        from types import SimpleNamespace
        invalid = candidates.new_full(candidates.shape, torch.inf)
        result = SimpleNamespace(position_error=invalid, orientation_error=invalid,
            arm_joint_positions=state['arm_joint_positions'][:,None].expand(-1,candidates.shape[1],-1))
    error = result.position_error.norm(dim=-1)
    angle = result.orientation_error.norm(dim=-1)
    joints = result.arm_joint_positions
    margin = torch.minimum(joints-limits[:, 0], limits[:, 1]-joints).amin(-1)
    clearance = collision.gripper_clearance(geometry, candidates, orientations,
        query_mask=allowed, maximum_distance_m=GRASP_CLEARANCE_M+.0001) if getattr(geometry, 'supports_query_mask', False) else collision.gripper_clearance(geometry, candidates, orientations, maximum_distance_m=GRASP_CLEARANCE_M+.0001)
    feasible = allowed & torch.isfinite(error) & (error <= PLANNING_POSITION_TOLERANCE_M) & (angle <= 1e-4) & (margin >= 0) & (clearance >= GRASP_CLEARANCE_M)
    bases = candidate_diagnostics['pregrasp_search_bases_wxyz']
    # All charts are geometric alternatives; the original default remains the
    # score reference. An equivalent 180deg chart is not a free wrist turn.
    rotation = wrist_deviation(orientations,bases[:,0])
    from gr00t.rl.pick.reference_placement import target_volume_centers
    centers = candidate_diagnostics.get('pregrasp_target_center_world_m')
    if centers is None:
        centers = target_volume_centers(points, mask, state['object_state'])
    gaps = candidate_diagnostics.get('pregrasp_candidate_start_plane_side_gaps_m')
    if gaps is None:
        # No obstacle query (e.g. an empty scene): neither side is constrained.
        gaps = candidates.new_full((*candidates.shape[:2], 2), torch.inf)
    placement_cost, center_error, side_deficit = grasp_geometry_cost(candidates, orientations, centers, gaps)
    cost, tilt_penalty = pregrasp_selection_cost(
        placement_cost, side_deficit, feasible, rotation)
    center_penalty,side_penalty=placement_score_terms(placement_cost,side_deficit)
    candidate_diagnostics.update(
        pregrasp_candidate_normal_centering_penalty_m=center_penalty,
        pregrasp_candidate_side_clearance_penalty_m=side_penalty,
        pregrasp_score_weights=dict(normal_centering=NORMAL_CENTERING_WEIGHT,
            side_clearance=SIDE_CLEARANCE_WEIGHT,wrist_angle=WRIST_ANGLE_WEIGHT),
        pregrasp_candidate_placement_cost_m=placement_cost,
        pregrasp_candidate_wrist_angle_rad=rotation,
        pregrasp_candidate_wrist_angle_penalty_m=tilt_penalty,
        pregrasp_candidate_center_error_m=center_error,
        pregrasp_candidate_side_clearance_deficit_m=side_deficit,
        pregrasp_candidate_selection_cost_m=cost)
    # Among equal geometric/wrist costs, prefer the nearest safe start.
    # Actual gap includes height projection and any obstacle accommodation.
    axial = candidate_diagnostics['pregrasp_candidate_axial_gap_m']
    order = pregrasp_candidate_order(cost, axial)
    choice = order
    selected_path, chosen, found, valid, evaluated, route_cost = route_pregrasp_bank(
        state, candidates, orientations, choice, cost, axial, placement_cost,
        side_deficit, tilt_penalty, limits, collision, geometry, dt, capacity)
    selected = (choice==chosen[:,None]).long().argmax(-1)
    rank_cost = cost.gather(1, choice)
    from gr00t.rl.data_collection.planning import record_search
    record_search(parameters={"position_world_m": candidates, "orientation_world_wxyz": orientations},
                  checks={"allowed": allowed, "reachable": feasible},
                  constraints={"position_error_m": {"op": "<=", "value": PLANNING_POSITION_TOLERANCE_M},
                               "orientation_error": {"op": "<=", "value": 1e-4},
                               "joint_margin_rad": {"op": ">=", "value": 0.0},
                               "clearance_m": {"op": ">=", "value": GRASP_CLEARANCE_M}},
                  scores={"selection_cost": cost, "normal_centering_penalty_m": center_penalty,
                          "side_clearance_penalty_m": side_penalty, "grip_center_error_m": center_error,
                          "side_clearance_deficit_m": side_deficit,
                          "placement_cost_m": placement_cost,
                          "wrist_angle_rad": rotation, "wrist_angle_penalty_m": tilt_penalty,
                          "position_error_m": error, "orientation_error": angle,
                          "joint_margin_rad": margin, "clearance_m": clearance},
                  selected_index=torch.where(found, chosen, -1),
                  policy="geometry_admitted_sparse_admissible_y")
    record_search(parameters={"position_world_m": candidates.gather(1,choice[...,None].expand(-1,-1,3))},
                  candidate_ids=choice, checks={"route_valid": valid},
                  evaluated={"route_valid": evaluated},
                  scores={"selection_cost": route_cost, "shortlist_cost_m": rank_cost,
                          "placement_cost_m": placement_cost.gather(1, choice)}, selected_index=torch.where(found, selected, -1),
                  policy="ranked_routes_in_batches_until_found")
    endpoint = candidates[torch.arange(len(points),device=points.device), chosen]
    endpoint_q = orientations[torch.arange(len(points),device=points.device), chosen]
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
        pregrasp_position_search_found=feasible.any(-1),
        transit_collision_free_route_found=found,
        pregrasp_candidate_reachable=feasible,
        pregrasp_candidate_position_error_m=error,
        pregrasp_candidate_joint_margin_rad=margin,
        pregrasp_candidate_clearance_m=clearance,
        pregrasp_candidate_count=torch.full_like(chosen,CANDIDATE_COUNT),
        pregrasp_route_candidates=choice,
        pregrasp_route_valid=valid,
        pregrasp_route_evaluated=evaluated,
        pregrasp_route_selection_cost_m=route_cost,
        pregrasp_selected_candidate=torch.where(found,chosen,-1),
        pregrasp_position_adjustment_m=endpoint-candidates[:,0],
        pregrasp_orientation_adjustment_rad=rotation.gather(1,chosen[:,None])[:,0],
        selection_policy='weighted_absolute_centering_clearance_and_wrist_angle')
