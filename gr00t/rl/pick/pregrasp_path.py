"""Collision-checked pose roadmap to a fixed pregrasp, followed by axial entry.

The roadmap changes the transit route, never the prescribed grasp orientation.
All scene rows, graph connections and parent chains remain on the input device.
"""

import torch

from gr00t.rl.auto_open.planning_geometry import _slerp
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M, path_clearance_with_escape
from gr00t.rl.pick.grasp_rules import grasp_orientation_at, grasp_rotation_travel


def select_geometry(geometry, rows):
    return geometry.select(rows) if hasattr(geometry, "select") else geometry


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
    rotation_rule=None,
    progress0=None,
    progress1=None,
    require_reachability=False,
):
    """Sample each connection at <=5 mm translation and <=0.05 rad rotation."""
    distance = (p1 - p0).norm(dim=-1)
    angle = 2 * (q0 * q1).sum(-1).abs().clamp_max(1).acos()
    if rotation_rule is not None:
        angle = grasp_rotation_travel(rotation_rule) * (progress1 - progress0).abs()
    steps = torch.maximum((distance / 0.005).ceil(), (angle / 0.05).ceil()).long().clamp_min(1)
    # A long connection is rejected, never validated with coarser samples.
    indices = torch.arange(257, device=p0.device)[None]
    active = indices <= steps[:, None]
    fraction = (indices / steps[:, None]).clamp_max(1).to(p0.dtype)
    p = p0[:, None] + fraction[..., None] * (p1 - p0)[:, None]
    q = (
        _slerp(q0[:, None], q1[:, None], fraction)
        if rotation_rule is None
        else grasp_orientation_at(
            rotation_rule, progress0[:, None] + fraction * (progress1 - progress0)[:, None]
        )
    )
    options = {"query_mask": active} if getattr(geometry, "supports_query_mask", False) else {}
    gap = collision.gripper_clearance(
        geometry, p, q, maximum_distance_m=GRASP_CLEARANCE_M + 0.0001, **options
    )
    original_start = (((p0 - state["ee_pos"]).norm(dim=-1) < 1e-6)
                      & ((q0 * state["ee_orn"]).sum(-1).abs() > 1 - 1e-6))
    valid = (steps <= 256) & path_clearance_with_escape(
        gap, p, active, allow_escape=original_start, orientations=q
    )
    if require_reachability:
        from gr00t.rl.auto_open.pose_planning import validate_pose_path

        # A colliding connection cannot be used; do not spend inverse solves
        # on its samples. This preserves the exact existing acceptance gates.
        rows = torch.where(valid)[0]
        if len(rows):
            reachable, _ = validate_pose_path(
                p[rows], q[rows], (steps[rows] + 1).clamp_max(257),
                state["root_states"][rows], state["arm_joint_positions"][rows], limits,
                start_residual_fade_m=original_start[rows].to(p.dtype) * .05,
                deduplicate_requests=True,
            )
            valid[rows] &= reachable
    return valid


def _halton(count, base, reference):
    index = torch.arange(1, count + 1, device=reference.device, dtype=torch.long)
    result = reference.new_zeros(count)
    factor = 1.0
    for _ in range(7):
        factor /= base
        result += (index % base) * factor
        index = torch.div(index, base, rounding_mode="floor")
    return result


def plan_pregrasp_path(state, end, end_q, limits, collision, geometry, *, rotation_rule=None,
                       require_reachability=False):
    """Try a direct connection; otherwise connect a bounded deterministic pose roadmap."""
    start, start_q = state["ee_pos"], state["ee_orn"]
    count = len(start)
    # Fixed storage size only; the route and its number of waypoints are scene-dependent.
    nodes = 66
    positions = end[:, None].expand(-1, nodes, -1).clone()
    orientations = end_q[:, None].expand(-1, nodes, -1).clone()
    positions[:, 0], orientations[:, 0] = start, start_q
    turns = end.new_ones(count, nodes)
    turns[:, 0] = 0
    direct = check_edges(
        state,
        start,
        start_q,
        end,
        end_q,
        limits,
        collision,
        geometry,
        rotation_rule=rotation_rule,
        progress0=end.new_zeros(count),
        progress1=end.new_ones(count),
        require_reachability=require_reachability,
    )
    lengths = torch.full((count,), 2, dtype=torch.long, device=end.device)
    connected = direct.clone()
    rows = torch.where(~direct)[0]
    if not len(rows):
        return positions, orientations, lengths, connected, turns
    local = {key: value[rows] for key, value in state.items()}
    scene = select_geometry(geometry, rows)
    local_rule = None if rotation_rule is None else {k: v[rows] for k, v in rotation_rule.items()}
    start, start_q, end, end_q = start[rows], start_q[rows], end[rows], end_q[rows]
    # Position and rotation progress are independent: rotation need not occur
    # during a vertical lift or at any other prescribed location.
    progress = _halton(48, 2, end)
    offsets = torch.stack([_halton(48, b, end) for b in (3, 5, 7)], -1) - 0.5
    random_p = start[:, None] + progress[None, :, None] * (end - start)[:, None]
    random_p += 0.6 * offsets[None]
    random_turn = _halton(48, 11, end)[None].expand(len(rows), -1)
    random_q = (
        _slerp(start_q[:, None], end_q[:, None], random_turn)
        if local_rule is None
        else grasp_orientation_at(local_rule, random_turn)
    )
    along, turn = torch.meshgrid(
        torch.linspace(0, 1, 4, device=end.device),
        torch.linspace(0, 1, 4, device=end.device),
        indexing="ij",
    )
    structured_p = start[:, None] + along.reshape(1, -1, 1) * (end - start)[:, None]
    structured_turn = turn.reshape(1, -1).expand(len(rows), -1)
    structured_q = (
        _slerp(start_q[:, None], end_q[:, None], structured_turn)
        if local_rule is None
        else grasp_orientation_at(local_rule, structured_turn)
    )
    p = torch.cat((start[:, None], random_p, structured_p, end[:, None]), 1)
    q = torch.cat((start_q[:, None], random_q, structured_q, end_q[:, None]), 1)
    node_turn = torch.cat(
        (end.new_zeros(len(rows), 1), random_turn, structured_turn, end.new_ones(len(rows), 1)), 1
    )
    # Neighbours in pose space, plus endpoint connections from every node.
    angles = 2 * torch.einsum("bni,bmi->bnm", q, q).abs().clamp_max(1).acos()
    metric = torch.cdist(p, p) + 0.15 * angles
    eye = torch.eye(nodes, dtype=torch.bool, device=p.device)[None]
    near = metric.masked_fill(eye, torch.inf).topk(8, largest=False).indices
    ends = torch.tensor([0, nodes - 1], device=p.device).expand(len(rows), nodes, -1)
    destinations = torch.cat((near, ends), -1).flatten(1)
    sources = torch.arange(nodes, device=p.device).repeat_interleave(10).expand(len(rows), -1)
    owner = torch.arange(len(rows), device=p.device)[:, None].expand_as(sources).flatten()
    src, dst = sources.flatten(), destinations.flatten()
    allowed = torch.zeros_like(src, dtype=torch.bool)
    if require_reachability:
        # Reject impossible vertices once before densely checking connections.
        # Vertex zero is the measured initial pose; inherited residual is handled
        # only by check_edges' bounded initial-prefix rule.
        from gr00t.rl.auto_open.pose_planning import solve_pose_grid, PLANNING_POSITION_TOLERANCE_M
        inverse = solve_pose_grid(
            p.double(), q.double(), local['root_states'].double(),
            local['arm_joint_positions'].double(), limits.double(),
            deduplicate_requests=True,
        )
        joints = inverse.arm_joint_positions
        margin = torch.minimum(joints - limits[:, 0], limits[:, 1] - joints).amin(-1)
        reachable = ((inverse.position_error.norm(dim=-1) <= PLANNING_POSITION_TOLERANCE_M)
                     & (inverse.orientation_error.norm(dim=-1) <= 1e-4) & (margin >= 0))
        inherited = ((p - local['ee_pos'][:, None]).norm(dim=-1) < 1e-6) & (
            (q * local['ee_orn'][:, None]).sum(-1).abs() > 1 - 1e-6)
        reachable |= inherited
        needed = reachable[owner, src] & reachable[owner, dst]
        query_edges = torch.where(needed)[0]
    else:
        query_edges = torch.arange(len(src), device=p.device)
    # Bound inverse/collision workspace without looping over environments.
    for offset in range(0, len(query_edges), 32):
        sl = query_edges[offset:offset + 32]
        batch = owner[sl]
        allowed[sl] = check_edges(
            {key: value[batch] for key, value in local.items()},
            p[batch, src[sl]],
            q[batch, src[sl]],
            p[batch, dst[sl]],
            q[batch, dst[sl]],
            limits,
            collision,
            select_geometry(scene, batch),
            rotation_rule=None
            if local_rule is None
            else {k: v[batch] for k, v in local_rule.items()},
            progress0=node_turn[batch, src[sl]],
            progress1=node_turn[batch, dst[sl]],
            require_reachability=require_reachability,
        )
    if local_rule is not None:
        allowed &= node_turn[owner, dst] >= node_turn[owner, src] - 1e-7
    adjacency = p.new_full((len(rows), nodes, nodes), torch.inf)
    edge_cost = metric[owner, src, dst].clamp_min(1e-5).masked_fill(~allowed, torch.inf)
    adjacency[owner, src, dst] = edge_cost
    if local_rule is None:
        adjacency[owner, dst, src] = edge_cost
    costs = p.new_full((len(rows), nodes), torch.inf)
    costs[:, 0] = 0
    parent = torch.zeros((len(rows), nodes), device=p.device, dtype=torch.long)
    for _ in range(nodes - 1):
        proposed, previous = (costs[:, :, None] + adjacency).min(1)
        improved = proposed < costs
        parent = torch.where(improved, previous, parent)
        costs = torch.minimum(costs, proposed)
    found = torch.isfinite(costs[:, -1])
    current = torch.full((len(rows),), nodes - 1, device=p.device, dtype=torch.long)
    reverse = torch.zeros((len(rows), nodes), device=p.device, dtype=torch.long)
    route_length = torch.ones_like(current)
    batch = torch.arange(len(rows), device=p.device)
    for step in range(nodes):
        reverse[:, step] = current
        route_length += (current != 0).long()
        current = parent[batch, current]
    index = (route_length[:, None] - 1 - torch.arange(nodes, device=p.device)).clamp_min(0)
    order = reverse.gather(1, index)
    valid_steps = torch.arange(nodes, device=p.device)[None] < route_length[:, None]
    order = torch.where(valid_steps, order, nodes - 1)
    positions[rows] = p.gather(1, order[..., None].expand(-1, -1, 3))
    orientations[rows] = q.gather(1, order[..., None].expand(-1, -1, 4))
    lengths[rows] = route_length
    connected[rows] = found
    turns[rows] = node_turn.gather(1, order)
    return positions, orientations, lengths, connected, turns


def retime_pregrasp(positions, turns, rule, dt, *, capacity=4096):
    """Smooth EE translation and permitted-axis rotations on the same timeline."""
    distance = (positions[:, 1:] - positions[:, :-1]).norm(dim=-1)
    rotation = grasp_rotation_travel(rule)
    segment_time = torch.maximum(
        distance / 0.15, (turns[:, 1:] - turns[:, :-1]).abs() * rotation[:, None] / 0.6
    ).clamp_min(1e-6)
    timeline = torch.cat((segment_time.new_zeros(len(positions), 1), segment_time.cumsum(-1)), -1)
    lengths = (1.875 * timeline[:, -1].double() / dt).ceil().long().clamp(1, capacity - 1) + 1
    indices = torch.arange(capacity, device=positions.device)[None]
    t = (indices / (lengths[:, None] - 1)).clamp_max(1).to(positions.dtype)
    t = t.pow(3) * (10 + t * (-15 + 6 * t))
    times = (timeline[:, -1:] * t).contiguous()
    right = torch.searchsorted(timeline.contiguous(), times, right=True).clamp(
        1, positions.shape[1] - 1
    )
    left = right - 1
    fraction = (times - timeline.gather(1, left)) / segment_time.gather(1, left)
    p0 = positions.gather(1, left[..., None].expand(-1, -1, 3))
    p1 = positions.gather(1, right[..., None].expand(-1, -1, 3))
    p = p0 + fraction[..., None] * (p1 - p0)
    u0, u1 = turns.gather(1, left), turns.gather(1, right)
    progress = u0 + fraction * (u1 - u0)
    terminal = indices >= lengths[:, None] - 1
    p = torch.where(terminal[..., None], positions[:, -1:], p)
    progress = torch.where(terminal, torch.ones_like(progress), progress).clamp(0, 1)
    return p, grasp_orientation_at(rule, progress), lengths
