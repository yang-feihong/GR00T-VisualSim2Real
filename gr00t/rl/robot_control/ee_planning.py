"""Passive EE pose roadmap with a fixed base and collision-query adapter.

State supplies ee_pos, ee_orn, root_states and arm_joint_positions. Geometry
supports select(rows); collision.gripper_clearance evaluates the caller's chosen
moving geometry (existing callers use jaws, optionally with a payload). This
predicts sampled geometry and IK only; it never writes actors or steps physics.
Callers may supply a bounded pose sampler; all routes retain the caller's
endpoint and the shared collision and inverse acceptance gates.
"""

import torch

from gr00t.rl.robot_control.precision import planning_precision
from gr00t.rl.robot_control.ee_pose_nodes import sample_pose_nodes, refine_pose_nodes

from gr00t.rl.robot_control.planning_geometry import _nlerp, _slerp
from gr00t.rl.robot_control.path_acceptance import contact_departure

EDGE_QUERY_BATCH_SIZE = 128


def _contact_path_clear(collision, geometry, p, q, gap, active, dt,
                        *, clearance_m, allow_escape=None, initial_gap=None):
    """Signed distance saturation must not veto an identifiable real contact.

    Keep custom/anonymous predicates strict. Geometry with a pair certificate
    can distinguish a saturated penetration bound from invalid geometry, and
    must still certify the whole timed departure and the normal endpoint gap.
    """
    valid = contact_departure(gap, active, dt, allow_escape=allow_escape,
                              endpoint_clearance_m=clearance_m,initial_gaps=initial_gap)
    if collision is not geometry or not hasattr(geometry, 'departure_clear'):
        return valid
    initial = active[:,0].clone()
    if allow_escape is not None:
        initial &= allow_escape
    rows = torch.where(initial)[0]
    if len(rows):
        last = torch.arange(active.shape[1],device=p.device)[None].expand_as(active).masked_fill(~active,-1).amax(-1)
        lengths = last[rows]+1
        pair_clear = geometry.select(rows).departure_clear(p[rows],q[rows],lengths,dt,
            torch.ones_like(rows,dtype=torch.bool),margin=0.)
        valid[rows] = pair_clear & (gap[rows,last[rows]] >= clearance_m)
    return valid


def _measured_start_gap(collision,geometry,state,clearance_m):
    if state is None or 'contact_ee_pos' not in state:
        return None
    if collision is geometry and hasattr(geometry,'departure_clear'):
        return None  # Original geometry inherits the actual pair/region bank.
    p,q=state['contact_ee_pos'][:,None],state['contact_ee_orn'][:,None]
    options=dict(maximum_distance_m=clearance_m+.0001)
    aperture=state.get('contact_gripper_aperture')
    if aperture is not None and hasattr(collision,'gripper_pose_clearance'):
        return collision.gripper_pose_clearance(geometry,p,q,aperture.reshape(-1,1),**options)[:,0]
    return collision.gripper_clearance(geometry,p,q,**options)[:,0]


def sampled_ee_contact_clear(collision, geometry, positions, orientations, lengths, dt,
                             *, clearance_m=.006, initial_state=None):
    """Certify contact grace on the final control-rate references after retiming."""
    active = torch.arange(positions.shape[1], device=positions.device)[None] < lengths[:, None]
    options = {'query_mask': active} if getattr(geometry, 'supports_query_mask', False) else {}
    gap = collision.gripper_clearance(geometry, positions, orientations,
        maximum_distance_m=clearance_m+.0001, **options)
    return _contact_path_clear(collision,geometry,positions,orientations,gap,active,dt,
                               clearance_m=clearance_m,
                               initial_gap=_measured_start_gap(collision,geometry,initial_state,clearance_m))


def select_geometry(geometry, rows):
    return geometry.select(rows) if hasattr(geometry, "select") else geometry


@planning_precision
def check_edges(
    state,
    p0,
    q0,
    p1,
    q1,
    limits,
    collision,
    geometry,
    *,
    clearance_m=0.006,
    translation_step_m=0.002, rotation_step_rad=0.025,
    normalized_linear=True, max_samples=513, inverse_probe=True, known_endpoints=None,
    screen_only=False,
    dt=.02,
):
    """Validate at the caller's reference resolution, or only screen geometry.

    A screen checks a subset of the same reference samples without IK. Passing
    a screen never certifies an edge: full collision and IK checks are required.
    """
    if len(p0) > EDGE_QUERY_BATCH_SIZE:
        results = []
        for begin in range(0, len(p0), EDGE_QUERY_BATCH_SIZE):
            rows = torch.arange(begin, min(begin + EDGE_QUERY_BATCH_SIZE, len(p0)), device=p0.device)
            results.append(check_edges(
                {key: value[rows] for key, value in state.items()},
                p0[rows], q0[rows], p1[rows], q1[rows], limits, collision,
                select_geometry(geometry, rows), clearance_m=clearance_m,
                translation_step_m=translation_step_m, rotation_step_rad=rotation_step_rad,
                normalized_linear=normalized_linear, max_samples=max_samples,
                inverse_probe=inverse_probe, screen_only=screen_only,
                dt=dt,
                known_endpoints=None if known_endpoints is None else known_endpoints[rows],
            ))
        return torch.cat(results)
    distance = (p1 - p0).norm(dim=-1)
    angle = 2 * (q0 * q1).sum(-1).abs().clamp_max(1).acos()
    steps = torch.maximum((distance / translation_step_m).ceil(), (angle / rotation_step_rad).ceil()).long().clamp_min(1)
    # A long connection is rejected, never validated with coarser samples.
    indices = torch.arange(max_samples, device=p0.device)[None]
    active = indices <= steps[:, None]
    fraction = (indices.to(p0.dtype) / steps[:, None]).clamp_max(1)
    p = ((1-fraction[..., None])*p0[:,None] + fraction[...,None]*p1[:,None]
         if normalized_linear else p0[:, None] + fraction[..., None] * (p1 - p0)[:, None])
    q = (_nlerp if normalized_linear else _slerp)(q0[:, None], q1[:, None], fraction)
    original_start = ((p0 - state["ee_pos"]).norm(dim=-1) < 1e-6) & (
        (q0 * state["ee_orn"]).sum(-1).abs() > 1 - 1e-6
    )
    if normalized_linear:
        # The publisher preserves the original command at reference zero.
        p[:,0] = torch.where(original_start[:,None],p0,p[:,0])
        q[:,0] = torch.where(original_start[:,None],q0,q[:,0])
    collision_mask = active
    if screen_only:
        probes = torch.stack((torch.zeros_like(steps),torch.ones_like(steps),steps//2,
                              (steps-1).clamp_min(0),steps),-1).clamp_max(max_samples-1)
        collision_mask = torch.zeros_like(active).scatter_(1,probes,True) & active
    query_p, query_q, query_mask = p, q, collision_mask
    if screen_only:
        # Keep the dense reference for the inherited-clearance calculation, but
        # send only the five requested samples to the collision backend.
        query_p = p.gather(1, probes[..., None].expand(-1, -1, 3))
        query_q = q.gather(1, probes[..., None].expand(-1, -1, 4))
        query_mask = collision_mask.gather(1, probes)
    options = {"query_mask": query_mask} if getattr(geometry, "supports_query_mask", False) else {}
    gap = collision.gripper_clearance(
        geometry, query_p, query_q, maximum_distance_m=clearance_m + 0.0001, **options
    )
    if screen_only:
        # Unknown gaps contribute neither a clearance claim nor a gained prefix.
        gap = gap.new_full(active.shape, -torch.inf).scatter_(1, probes, gap)
        gap = torch.where(collision_mask,gap,-torch.inf)
    valid = (steps < max_samples) & _contact_path_clear(
        collision,geometry,p,q,gap,collision_mask,dt,
        allow_escape=original_start & (steps < max_samples),clearance_m=clearance_m,
        initial_gap=_measured_start_gap(collision,geometry,state,clearance_m)
    )
    if screen_only:
        return valid
    from gr00t.rl.robot_control.pose_planning import validate_pose_path

    # A colliding connection cannot be used; do not spend inverse solves
    # on its samples. This preserves the exact existing acceptance gates.
    rows = torch.where(valid)[0]
    if not inverse_probe:
        if len(rows):
            reachable, _ = validate_pose_path(
                p[rows], q[rows], (steps[rows]+1).clamp_max(max_samples),
                state['root_states'][rows], state['arm_joint_positions'][rows], limits,
                start_residual_fade_m=original_start[rows].to(p.dtype)*.05,
                deduplicate_requests=True)
            valid[rows] &= reachable
        return valid

    reference_ok = (torch.isfinite(p).all(-1) & torch.isfinite(q).all(-1)
                    & ((q.norm(dim=-1)-1).abs() <= 1e-4))
    valid &= (~active | reference_ok).all(-1)
    checked = torch.zeros_like(active)
    if known_endpoints is not None:
        if known_endpoints.shape != (len(p),2) or known_endpoints.dtype != torch.bool:
            raise ValueError('Known endpoint flags must be a boolean [edges,2] mask')
        end_index = steps.clamp_max(max_samples-1)
        edge_index = torch.arange(len(p),device=p.device)
        def normalized(value):
            return value/torch.linalg.vector_norm(value,dim=-1,keepdim=True).clamp_min(1e-12)
        same_start = (p[:,0] == p0).all(-1) & (normalized(q[:,0]) == normalized(q0)).all(-1)
        same_end = ((p[edge_index,end_index] == p1).all(-1)
                    & (normalized(q[edge_index,end_index]) == normalized(q1)).all(-1))
        checked[:,0] = known_endpoints[:,0] & same_start
        checked[edge_index,end_index] = known_endpoints[:,1] & same_end

    def check_queries(candidate_rows, query):
        # Two inheritance classes are batched independently; no environment loop.
        for inherits in (False,True):
            local_rows = candidate_rows[(original_start[candidate_rows] == inherits)
                                        & query[candidate_rows].any(-1)]
            if not len(local_rows):
                continue
            mask = query[local_rows].clone()
            if inherits:
                mask[:,0] = True
            reachable, _ = validate_pose_path(
                p[local_rows], q[local_rows], steps[local_rows]+1,
                state['root_states'][local_rows],state['arm_joint_positions'][local_rows],limits,
                start_residual_fade_m=.05 if inherits else None,
                checked_mask=mask,deduplicate_requests=True)
            valid[local_rows] &= reachable

    rows = torch.where(valid)[0]
    if len(rows):
        # Reject unstable endpoint neighborhoods before solving interior probes.
        # These are original reference samples; remaining samples are still checked.
        inward = torch.stack((torch.ones_like(steps), (steps-1).clamp_min(0)), -1)
        inward = inward.clamp_max(max_samples-1)
        boundary_mask = torch.zeros_like(active)
        boundary_mask.scatter_(1, inward, True)
        check_queries(rows, boundary_mask & active & ~checked)
        checked |= boundary_mask & active
    rows = torch.where(valid)[0]
    if len(rows):
        golden = ((torch.arange(1,4,device=p.device,dtype=p.dtype)*(5**.5-1)/2)%1)
        fraction = torch.cat((p.new_tensor([0.,.5,1.]),golden))
        probes = (steps[:,None]*fraction).long()
        probes = torch.cat((probes,(steps-1).clamp_min(0)[:,None]),1).clamp_max(max_samples-1)
        probe_mask = torch.zeros_like(active)
        probe_mask.scatter_(1,probes,True)
        check_queries(rows,probe_mask & active & ~checked)
        checked |= probe_mask & active
    rows = torch.where(valid)[0]
    if len(rows):
        check_queries(rows,active & ~checked)
    return valid


@planning_precision
def plan_ee_path(
    state, end, end_q, limits, collision, geometry, *, clearance_m=0.006, node_sampler=sample_pose_nodes, node_refiner=refine_pose_nodes, dt=.02, edge_budget=256, neighbors=8, max_pose_nodes=128, clearance_cost=None
):
    """Try direct motion, then connect a bounded deterministic pose roadmap.

    An optional refiner replaces intermediate proposals and their inverse records;
    it must preserve the fixed first and last poses.
    """
    start, start_q = state["ee_pos"], state["ee_orn"]
    count = len(start)
    # At most sixteen accepted connections; unused output slots repeat the goal.
    nodes = 17
    positions = end[:, None].expand(-1, nodes, -1).clone()
    orientations = end_q[:, None].expand(-1, nodes, -1).clone()
    positions[:, 0], orientations[:, 0] = start, start_q
    edge_options = dict(translation_step_m=.002, rotation_step_rad=.025,
                        normalized_linear=True, max_samples=513, inverse_probe=True, dt=dt)
    direct = check_edges(
        state,
        start,
        start_q,
        end,
        end_q,
        limits,
        collision,
        geometry,
        clearance_m=clearance_m, **edge_options,
    )
    lengths = torch.full((count,), 2, dtype=torch.long, device=end.device)
    connected = direct.clone() if clearance_cost is None else torch.zeros_like(direct)
    return _lazy_pose_roadmap(state,end,end_q,limits,collision,geometry,node_sampler,
                              positions,orientations,lengths,connected,clearance_m,
                              node_refiner=node_refiner, dt=dt, edge_budget=edge_budget, neighbors=neighbors, max_pose_nodes=max_pose_nodes,
                              clearance_cost=clearance_cost, direct_clear=direct)

def _lazy_pose_roadmap(state, end, end_q, limits, collision, geometry, node_sampler,
                       positions, orientations, lengths, connected, clearance_m, *, node_refiner=None, dt=.02,
                       edge_budget=256, neighbors=8, max_pose_nodes=128, clearance_cost=None, direct_clear=None):
    """Lazy bounded edges; task-specific larger budgets are opt-in."""
    if not 1 <= edge_budget <= 2048 or not 1 <= max_pose_nodes <= 256 or not 1 <= neighbors <= 32:
        raise ValueError("Invalid bounded EE roadmap budget")
    rows = torch.where(~connected)[0]
    if not len(rows):
        return positions, orientations, lengths, connected
    local = {key: value[rows] for key, value in state.items()}
    scene = select_geometry(geometry, rows)
    pp, qq = node_sampler(local, end[rows], end_q[rows], limits)
    if pp.shape[1] > max_pose_nodes or qq.shape[1] != pp.shape[1]:
        raise ValueError("EE node sampler exceeds its configured intermediate-node budget")
    p = torch.cat((local['ee_pos'][:, None], pp, end[rows, None]), 1)
    q = torch.cat((local['ee_orn'][:, None], qq, end_q[rows, None]), 1)
    count, nodes = p.shape[:2]
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid, PLANNING_POSITION_TOLERANCE_M
    inverse = solve_pose_grid(p, q, local['root_states'],
                             local['arm_joint_positions'], limits,deduplicate_requests=True)
    if node_refiner is not None:
        p, q, inverse = node_refiner(local, p, q, inverse, limits)
    margin = torch.minimum(inverse.arm_joint_positions-limits[:, 0],
                           limits[:, 1]-inverse.arm_joint_positions).amin(-1)
    valid = ((inverse.position_error.norm(dim=-1) <= PLANNING_POSITION_TOLERANCE_M)
             & (inverse.orientation_error.norm(dim=-1) <= 1e-4) & (margin >= 0))
    verified_vertices = valid.clone()
    inherited = ((p-local['ee_pos'][:, None]).norm(dim=-1) < 1e-6) & (
        (q*local['ee_orn'][:, None]).sum(-1).abs() > 1-1e-6)
    valid |= inherited
    options = {'query_mask': valid} if getattr(scene, 'supports_query_mask', False) else {}
    gap = collision.gripper_clearance(scene, p, q, maximum_distance_m=clearance_m+.0001, **options)
    valid &= (gap >= clearance_m) | inherited
    metric = torch.cdist(p, p) + .15*2*torch.einsum('bni,bmi->bnm',q,q).abs().clamp_max(1).acos()
    eye = torch.eye(nodes, device=p.device, dtype=torch.bool)[None]
    candidate = metric.masked_fill(~valid[:, None] | eye, torch.inf).topk(min(neighbors, nodes-1), largest=False).indices
    allowed = torch.zeros_like(metric, dtype=torch.bool)
    allowed.scatter_(2, candidate, True)
    allowed[:, :, 0] = True
    allowed[:, :, -1] = True
    allowed |= allowed.transpose(1, 2).clone()
    allowed &= valid[:, :, None] & valid[:, None, :] & ~eye
    allowed[:, 0, -1] = False
    allowed[:, -1, 0] = False
    adjacency = metric.clamp_min(1e-5).masked_fill(~allowed, torch.inf)
    checked = torch.zeros_like(allowed)
    priced = torch.zeros_like(allowed)
    def price_edges(requested):
        if clearance_cost is None:
            return
        oo, aa, bb = torch.where(requested & ~priced)
        for begin in range(0, len(oo), EDGE_QUERY_BATCH_SIZE):
            owner, a, b = (v[begin:begin+EDGE_QUERY_BATCH_SIZE] for v in (oo, aa, bb))
            fraction = torch.linspace(0,1,9,device=p.device,dtype=p.dtype)[None]
            pp = torch.lerp(p[owner,a,None],p[owner,b,None],fraction[...,None])
            qq = _slerp(q[owner,a,None],q[owner,b,None],fraction)
            active = torch.ones(pp.shape[:2],device=p.device,dtype=torch.bool)
            penalty = clearance_cost(rows[owner], pp, qq, active)
            integral = ((penalty[:,:-1]+penalty[:,1:])*.5).mean(-1)
            metric[owner,a,b] *= 1+integral
            priced[owner,a,b] = True
    if clearance_cost is not None:
        # Only the task-selected obstacle contributes this soft objective.
        # Integrate over each connection, including its interior, without
        # changing the dense 2mm/0.025rad hard collision certificate.
        allowed[:,0,-1] = direct_clear[rows]
        price_edges(allowed)
        adjacency = metric.clamp_min(1e-5).masked_fill(~allowed,torch.inf)
    screened_cache = torch.zeros_like(allowed)
    used = torch.zeros(count, device=p.device, dtype=torch.long)
    solved = torch.zeros(count, device=p.device, dtype=torch.bool)
    bridge_mode = torch.zeros_like(solved)
    batch = torch.arange(count, device=p.device)
    # Sixteen connections bound route complexity; only requested edges are solved.
    # Preserve the default 32 rounds; only larger task budgets add screen rounds.
    rounds = (edge_budget+7)//8 + (8 if edge_budget > 256 else 0)
    for _ in range(rounds):
        completed_queries = 0
        costs = p.new_full((count, nodes), torch.inf); costs[:, 0] = 0
        parent = torch.zeros(count, nodes, device=p.device, dtype=torch.long)
        # Known reachability excludes redundant directed connections.
        reachable = (checked & torch.isfinite(adjacency)) | eye
        for _ in range((nodes-1).bit_length()):
            links = reachable.to(torch.float32)
            reachable = torch.bmm(links, links) > 0
        bridge_mode |= ~solved & (used >= 3*edge_budget//4)
        bridge_phase = ~solved & bridge_mode
        frontier = reachable[:,0,:,None] & reachable[:,:,-1][:,None,:] & ~checked & ~reachable
        frontier[:,0,-1] = False
        frontier &= valid[:,:,None] & valid[:,None,:]
        priority = bridge_phase[:,None,None] & frontier
        price_edges(priority)
        adjacency = torch.where(priority, metric.clamp_min(1e-5), adjacency)
        search_cost = adjacency * torch.where(checked, 1., 2.)
        linked = reachable[:, 0, -1]
        search_cost = search_cost.masked_fill(linked[:, None, None] & ~checked, torch.inf)
        for _ in range(16):
            proposed, previous = (costs[:, :, None]+search_cost).min(1)
            parent = torch.where(proposed < costs, previous, parent)
            costs = torch.minimum(costs, proposed)
        found = torch.isfinite(costs[:, -1]) & ~solved
        current = torch.full((count,),nodes-1,device=p.device,dtype=torch.long)
        reverse = torch.zeros(count,17,device=p.device,dtype=torch.long)
        route_length = torch.ones_like(current)
        for step in range(17):
            reverse[:, step] = current
            route_length += (current != 0).long()
            current = parent[batch,current]
        found &= route_length <= 17
        index = (route_length[:,None]-1-torch.arange(17,device=p.device)).clamp(0,16)
        order = reverse.gather(1,index)
        edge = torch.arange(16,device=p.device)[None] < route_length[:,None]-1
        source, target = order[:,:-1], order[:,1:]
        goal_cost = p.new_full((count,nodes),torch.inf);goal_cost[:,-1]=0
        for _ in range(16):
            proposed = (search_cost+goal_cost[:,None,:]).min(-1).values
            goal_cost = torch.minimum(goal_cost,proposed)
        bridge_score = costs[:,:,None]+search_cost+goal_cost[:,None,:]
        eligible = ~eye&~checked&~reachable&found[:,None,None]&torch.isfinite(adjacency)
        eligible[:,:,0] = False
        eligible[:,-1,:] = False
        # Join the two verified frontiers before exploring more speculative branches.
        joining = priority.flatten(1).any(-1)
        eligible = torch.where(joining[:,None,None], priority, eligible)
        bridge_score = torch.where(joining[:,None,None], metric, bridge_score)
        bridge_score.masked_fill_(~eligible,torch.inf)
        scores,pairs = bridge_score.flatten(1).topk(32,largest=False)
        keep = torch.isfinite(scores)&(torch.arange(32,device=p.device)[None] < edge_budget-used[:,None])
        owner,slot = torch.where(keep)
        a,b = pairs[owner,slot]//nodes,pairs[owner,slot]%nodes
        if len(owner):
            screened = screened_cache[owner,a,b].clone()
            need = torch.where(~screened)[0]
            if len(need):
                completed_queries += len(need)
                no,na,nb = owner[need],a[need],b[need]
                screened[need] = check_edges({key:value[no] for key,value in local.items()},
                    p[no,na],q[no,na],p[no,nb],q[no,nb],limits,collision,select_geometry(scene,no),
                    clearance_m=clearance_m,translation_step_m=.002,rotation_step_rad=.025,
                    normalized_linear=True,max_samples=513,screen_only=True,dt=dt)
                screened_cache[no,na,nb] = screened[need]
            rejected=~screened
            checked[owner[rejected],a[rejected],b[rejected]]=True
            adjacency[owner[rejected],a[rejected],b[rejected]]=torch.inf
            survivors=torch.zeros_like(keep);survivors[owner,slot]=screened
            take=(survivors.cumsum(-1)[owner,slot] <= 8) & screened
            owner,a,b=owner[take],a[take],b[take]
        if len(owner):
            completed_queries += len(owner)
            for begin in range(0,len(owner),EDGE_QUERY_BATCH_SIZE):
                sl=slice(begin,begin+EDGE_QUERY_BATCH_SIZE);oo,aa,bb=owner[sl],a[sl],b[sl]
                clear=check_edges({key:value[oo] for key,value in local.items()},
                    p[oo,aa],q[oo,aa],p[oo,bb],q[oo,bb],limits,collision,select_geometry(scene,oo),
                    clearance_m=clearance_m, translation_step_m=.002,rotation_step_rad=.025,
                    normalized_linear=True,max_samples=513,inverse_probe=True,dt=dt,
                    known_endpoints=torch.stack((verified_vertices[oo,aa],verified_vertices[oo,bb]),-1))
                checked[oo,aa,bb]=True
                bad=~clear
                adjacency[oo[bad],aa[bad],bb[bad]]=torch.inf
            used.scatter_add_(0,owner,torch.ones_like(owner))
        complete = (~edge | (checked[batch[:,None],source,target]
                    & torch.isfinite(adjacency[batch[:,None],source,target]))).all(-1) & found
        accepted=torch.where(complete)[0]
        if len(accepted):
            output_width=positions.shape[1]
            active=torch.arange(output_width,device=p.device)[None] < route_length[accepted,None]
            route_order=torch.full((len(accepted),output_width),nodes-1,device=p.device,dtype=torch.long)
            route_order[:,:17]=order[accepted]
            route_order=torch.where(active,route_order,nodes-1)
            positions[rows[accepted]]=p[accepted].gather(1,route_order[:,:,None].expand(-1,-1,3))
            orientations[rows[accepted]]=q[accepted].gather(1,route_order[:,:,None].expand(-1,-1,4))
            lengths[rows[accepted]]=route_length[accepted]
            connected[rows[accepted]]=True
            solved[accepted]=True
        reopen = ~solved & ~found & ~bridge_mode & (used < edge_budget)
        bridge_mode |= reopen
        continuing = bool(((~solved)&(found|reopen)&(used<edge_budget)).any())
        # The existing host decision above waits for the new screens/edge
        # certificates. Each counted request changed this finite search's
        # checked/cache state; repeating a log or idle timer cannot count.
        from gr00t.rl.data_collection.progress import completed_planning_work
        completed_planning_work('ee_roadmap_checked_requests', completed_queries)
        if not continuing:
            break
    return positions,orientations,lengths,connected
