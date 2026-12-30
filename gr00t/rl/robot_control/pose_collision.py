"""Passive full-robot SE(2) collision prediction and bounded route search.

No actor writes or physics steps. Scene adapters supply ``clear(rows, corners,
margin)``; robot FK is evaluated once at the supplied joint snapshot. This is a
geometric prediction, not a replacement for runtime contact monitoring.
"""

import torch

from gr00t.rl.robot_control.precision import planning_precision

from gr00t.rl.robot_control.base_trajectory import wrapped_angle
from gr00t.rl.robot_control.motion_math import _quat_rotate, _yaw_from_wxyz
from gr00t.rl.robot_control.robot_collision_model import RobotCollisionModel

ROUTE_SAMPLING_RESOLUTION_M = 0.01
LOCOMOTION_HORIZONTAL_CLEARANCE_M = 0.05
LOCOMOTION_VERTICAL_CLEARANCE_M = 0.025
# Common soft proposal reserve, above the hard physical-distance certificate.
LOCOMOTION_PROXY_CLEARANCE_M = LOCOMOTION_HORIZONTAL_CLEARANCE_M + 0.03


def pose_collision_margin(reference, *, sampling_margin=0.0):
    """World-axis padding shared by spawn prediction and route prediction."""
    return reference.new_tensor([0.005 + sampling_margin, 0.005 + sampling_margin, 0.005])


def locomotion_collision_margin(reference):
    """One physical-distance rule for dog, standing legs, arm and gripper."""
    return reference.new_tensor([LOCOMOTION_HORIZONTAL_CLEARANCE_M,
                                 LOCOMOTION_HORIZONTAL_CLEARANCE_M,
                                 LOCOMOTION_VERTICAL_CLEARANCE_M])


def approach_pose_collision_margin(reference):
    """Route sampling supplies the remaining half-resolution in XY."""
    margin = locomotion_collision_margin(reference)
    margin[:2] -= ROUTE_SAMPLING_RESOLUTION_M / 2
    return margin


class RobotPoseCollision:
    @planning_precision
    def __init__(self, model, roots, joints, obstacles, *, ground_z=None):
        self.obstacles = obstacles
        self.margin = pose_collision_margin(roots)
        self.height = roots[:, 2].clone()
        self.ground_z = ground_z
        center, axes = model.local_boxes(joints)
        center, axes = center.to(roots), axes.to(roots)
        signs = center.new_tensor([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        corners = center[:, :, None] + torch.einsum(
            "nbij,bkj->nbki", axes, signs[None] * model.half.to(center)[:, None]
        )
        # Keep measured roll/pitch; vary only world yaw and XY during prediction.
        q = roots[:, 3:7]
        yaw = _yaw_from_wxyz(q)
        self.departure_start = torch.cat((roots[:, :2], yaw[:, None]), -1)
        # Runtime callers can derive yaw in command precision before entering
        # the float64 planner. CUDA atan2/rounding need not equal float64 yaw
        # rounded afterwards. Keep that actual representation too; do not
        # widen the positional identity test or renew contact at virtual nodes.
        self.departure_yaw_command = _yaw_from_wxyz(q.float()).to(roots)
        # All real-start base routes share the same bounded departure rule.
        # Virtual search nodes cannot renew it (_departure_route_clear).
        self.allow_initial_contact = True
        self.departure_dt = .02
        world = _quat_rotate(
            q[:, None, None].expand(*corners.shape[:-1], 4).reshape(-1, 4), corners.reshape(-1, 3)
        ).reshape_as(corners)
        self.corners = rotate_z(world, -yaw[:, None, None])
        self.contact_part_bodies = getattr(model, "body_indices",
            torch.arange(len(model.half),device=roots.device))
        self.nonfoot = model.nonfoot
        self.radius = self.corners[..., :2].norm(dim=-1).amax((1, 2))

    @classmethod
    def from_env(cls, env, state, obstacles, *, ground_z=None):
        model = getattr(env, "_shared_robot_collision_model", None)
        if model is None:
            model = getattr(env, "_door_robot_reset_geometry", None)
        if model is None:
            model = RobotCollisionModel(list(env.dof_names), env.device)
        env._shared_robot_collision_model = model
        return cls(model, state["root_states"], state["dof_pos"], obstacles, ground_z=ground_z)

    @planning_precision
    def clear(self, rows, poses, *, sampling_margin=0.0):
        """One boolean per pose; rows map poses to their source scene/snapshot."""
        rows, poses = rows.reshape(-1), poses.reshape(-1, 3)
        result = torch.ones(len(rows), device=poses.device, dtype=torch.bool)
        for begin in range(0, len(rows), 512):
            end = begin + 512
            owner, pose = rows[begin:end], poses[begin:end]
            corners = rotate_z(self.corners[owner], pose[:, None, None, 2])
            shift = torch.cat((pose[:, :2], self.height[owner, None]), -1)
            corners = corners + shift[:, None, None]
            # Geometric clearance; runtime gait/contact monitoring stays separate.
            margin = self.margin.to(corners) + corners.new_tensor([sampling_margin, sampling_margin, 0.0])
            clear = self.obstacles.clear(owner, corners, margin=margin).all(-1)
            if self.ground_z is not None:
                lower = corners[..., 2].amin(-1)
                clear &= ~((lower < self.ground_z[owner, None] - 0.005) & self.nonfoot).any(-1)
            result[begin:end] = clear & torch.isfinite(pose).all(-1)
        return result

    def clear_pairs(self, rows, poses, *, sampling_margin=0.):
        corners = rotate_z(self.corners[rows], poses[:, None, None, 2])
        corners += torch.cat((poses[:, :2], self.height[rows, None]), -1)[:, None, None]
        margin = self.margin.to(corners) + corners.new_tensor([sampling_margin, sampling_margin, 0.])
        if hasattr(self.obstacles, 'clear_pairs'):
            result = self.obstacles.clear_pairs(rows, corners, margin)
            if isinstance(result, tuple):
                pairs, strict = result
            else:
                pairs, strict = result, result.new_ones(result.shape[:2])
        else:
            # Aggregated mesh queries cannot identify inherited contact pairs.
            strict = self.obstacles.clear(rows, corners, margin)
            pairs = strict.new_ones((*strict.shape, 0))
        if self.ground_z is not None:
            strict &= ~((corners[..., 2].amin(-1) < self.ground_z[rows, None]-.005)
                        & self.nonfoot)
        strict &= torch.isfinite(poses).all(-1)[:, None]
        return pairs.flatten(1), strict.all(-1)


def rotate_z(points, yaw):
    x, y, z = points.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c * x - s * y, s * x + c * y, z), -1)


class _PoseContactScene:
    """Use the common contact-region history for base-pose departures."""
    def __init__(self, checker):
        self.checker = checker
        self.contact_part_bodies = checker.contact_part_bodies

    def contact_obstacle_bounds(self, rows):
        from gr00t.rl.robot_control.contact_regions import authored_obstacle_bounds
        return authored_obstacle_bounds(self.checker.obstacles,rows)

    def contact_obstacle_bodies(self, rows):
        from gr00t.rl.robot_control.contact_regions import authored_obstacle_bodies
        return authored_obstacle_bodies(self.checker.obstacles,rows)

    def contact_region_corners(self, rows, poses):
        c = self.checker
        world = rotate_z(c.corners[rows], poses[:,None,None,2])
        return world + torch.cat((poses[:,:2],c.height[rows,None]),-1)[:,None,None]

    def clear_pairs(self, rows, poses, margin):
        from gr00t.rl.robot_control.scene_collision import paired_scene_clear
        c = self.checker
        world = self.contact_region_corners(rows, poses)
        pairs, strict = paired_scene_clear(c.obstacles,rows,world,margin)
        if c.ground_z is not None:
            strict &= ~((world[...,2].amin(-1)<c.ground_z[rows,None]-.005)&c.nonfoot)
        strict &= torch.isfinite(poses).all(-1)[:,None]
        return pairs, strict


def _regional_pose_departure(checker, rows, poses, times, inherited, resolution):
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    margin = checker.margin.to(poses)+poses.new_tensor([resolution/2,resolution/2,0.])
    history = SceneContactDeparture(_PoseContactScene(checker), rows, poses[:,0],
        margin,poses.shape[1],allow_escape=inherited)
    count,width = poses.shape[:2]
    pair_count=max(1,history.initial_pairs.shape[-1])
    chunk=max(1,min(64,4194304//max(1,count*pair_count)))
    owners=torch.arange(count,device=poses.device)
    for begin in range(0,width,chunk):
        sample=torch.arange(begin,min(width,begin+chunk),device=poses.device)
        oo=owners[:,None].expand(-1,len(sample)).flatten()
        ss=sample[None].expand(count,-1).flatten()
        history.observe(oo,ss,poses[oo,ss],margin,checker.departure_dt,
                        sample_times_s=times[oo,ss])
    lengths=torch.full_like(rows,width)
    return history.finish(lengths,checker.departure_dt,sample_times_s=times)


def _departure_route_clear(checker, rows, start, waypoints, resolution):
    """Certify only real-start departures, with one clock across all segments."""
    from gr00t.rl.robot_control.base_trajectory import BaseTrajectoryConfig
    config = getattr(checker, 'departure_config', BaseTrajectoryConfig())
    vertices = torch.cat((start[:, None], waypoints), 1)
    valid = torch.isfinite(vertices).all(-1).all(-1)
    if not valid.all():
        selected = torch.where(valid)[0]
        result = torch.zeros_like(valid)
        if len(selected):
            result[selected] = _departure_route_clear(
                checker, rows[selected], start[selected], waypoints[selected], resolution)
        return result
    # Search edges from virtual nodes must not renew the original exemption.
    original = checker.departure_start[rows].to(start)
    difference = start-original
    difference[:, 2] = wrapped_angle(difference[:, 2])
    inherited = difference.abs().amax(-1) < 1e-7
    if hasattr(checker, 'departure_yaw_command'):
        command_yaw_difference = wrapped_angle(start[:, 2]-checker.departure_yaw_command[rows])
        inherited |= ((difference[:, :2].abs().amax(-1) < 1e-7)
                      & (command_yaw_difference.abs() < 1e-7))
    elapsed = start.new_zeros(len(rows))
    poses, times = [], []
    for segment in range(waypoints.shape[1]):
        delta = vertices[:, segment+1]-vertices[:, segment]
        delta[:, 2] = wrapped_angle(delta[:, 2])
        travel = delta[:, :2].norm(dim=-1)+checker.radius[rows]*delta[:, 2].abs()
        if segment and not (travel > 0).any():
            continue
        steps = torch.ceil(travel/resolution).long().clamp_min(1)
        duration = torch.maximum(delta[:, :2].norm(dim=-1)/config.linear_speed_m_s,
                                 delta[:, 2].abs()/config.angular_speed_rad_s)
        duration = torch.ceil(duration/checker.departure_dt)*checker.departure_dt
        fraction = (torch.arange(int(steps.max())+1, device=start.device)[None]
                    / steps.to(start.dtype)[:, None]).clamp_max(1)
        poses.append(vertices[:, segment, None]+fraction[..., None]*delta[:, None])
        times.append(elapsed[:, None]+fraction*duration[:, None])
        elapsed += duration
    poses, times = torch.cat(poses, 1), torch.cat(times, 1)
    if hasattr(checker, 'contact_part_bodies'):
        return valid & _regional_pose_departure(checker,rows,poses,times,inherited,resolution)

    # Evaluate the same pair-wise departure predicate in time order. Only
    # initial contacts and permanent separation bits need to survive a sample;
    # a dense [route,pair,time] float history/cummax index is redundant.
    from gr00t.rl.robot_control.path_acceptance import INITIAL_CONTACT_GRACE_S
    first_pairs, first_strict = checker.clear_pairs(rows,poses[:,0],
        sampling_margin=resolution/2)
    valid &= first_strict
    allowed = ~first_pairs & inherited[:,None]
    separated = first_pairs.clone()
    valid &= (first_pairs | (allowed & ~separated
        & (times[:,:1] < INITIAL_CONTACT_GRACE_S-1e-9))).all(-1)
    pair_count = max(1,first_pairs.shape[-1])
    chunk = max(1,min(64,4194304//max(1,len(rows)*pair_count)))
    for begin in range(1,poses.shape[1],chunk):
        # A failed route cannot become valid at a later sample. Keep checking
        # every sample of surviving routes, without querying rejected rows.
        active = torch.where(valid)[0]
        if not len(active):
            break
        points = poses[active,begin:begin+chunk]
        owners = rows[active,None].expand(points.shape[:2]).reshape(-1)
        pairs,strict = checker.clear_pairs(owners,points.reshape(-1,3),
            sampling_margin=resolution/2)
        accepted = strict.reshape(points.shape[:2]).all(-1)
        pairs = pairs.reshape(len(active),points.shape[1],-1)
        active_allowed = allowed[active]
        active_separated = separated[active]
        for offset in range(points.shape[1]):
            clear = pairs[:,offset]
            inherited_now = (active_allowed & ~active_separated
                & (times[active,begin+offset,None] < INITIAL_CONTACT_GRACE_S-1e-9))
            accepted &= (clear | inherited_now).all(-1)
            active_separated |= clear
        valid[active] &= accepted
        separated[active] = active_separated
    # Even a short route must finish outside every inherited clearance deficit.
    active = torch.where(valid)[0]
    if len(active):
        valid[active] &= checker.clear(rows[active], waypoints[active, -1],
                                      sampling_margin=resolution/2)
    return valid


@planning_precision
def route_is_clear(checker, rows, start, waypoints, *, resolution=ROUTE_SAMPLING_RESOLUTION_M):
    """Check every segment including turn sweeps; inflate by half sample spacing.

    XY travel + robot radius * yaw travel bounds every collider point's motion.
    The same shortest-yaw linear interpolation is used by BasePoseTrajectory.
    """
    if getattr(checker, 'allow_initial_contact', False):
        blocked = ~checker.clear(rows, start, sampling_margin=resolution/2)
        if blocked.any():
            result = torch.zeros(len(rows), device=start.device, dtype=torch.bool)
            selected = torch.where(blocked)[0]
            result[selected] = _departure_route_clear(
                checker, rows[selected], start[selected], waypoints[selected], resolution)
            selected = torch.where(~blocked)[0]
            if len(selected):
                result[selected] = route_is_clear(
                    checker, rows[selected], start[selected], waypoints[selected], resolution=resolution)
            return result
    vertices = torch.cat((start[:, None], waypoints), 1)
    valid = torch.isfinite(vertices).all(-1).all(-1)
    for segment in range(waypoints.shape[1]):
        active = torch.where(valid)[0]
        if not len(active):
            break
        delta = vertices[active, segment + 1] - vertices[active, segment]
        delta[:, 2] = wrapped_angle(delta[:, 2])
        travel = delta[:, :2].norm(dim=-1) + checker.radius[rows[active]] * delta[:, 2].abs()
        if segment:
            # The preceding segment already checked this vertex. Held goal
            # padding adds no motion and must not repeat the same BVH query.
            moving = travel>0
            active,delta,travel = active[moving],delta[moving],travel[moving]
            if not len(active):
                continue
        steps = torch.ceil(travel / resolution).long().clamp_min(1)
        count = int(steps.max()) + 1
        for begin in range(0, count, 64):
            live = torch.where(valid[active])[0]
            if not len(live):
                break
            indices = torch.arange(begin, min(begin + 64, count), device=start.device)
            fraction = (indices[None].to(start.dtype) / steps[live, None]).clamp_max(1)
            poses = vertices[active[live], segment, None] + fraction[..., None] * delta[live, None]
            owners = rows[active[live], None].expand(poses.shape[:2])
            clear = checker.clear(
                owners.flatten(), poses.reshape(-1, 3), sampling_margin=resolution / 2
            ).reshape(poses.shape[:2])
            valid[active[live]] &= clear.all(-1)
        if not bool(valid.any()):
            break
    return valid


@planning_precision
def plan_pose_routes(checker, rows, start, goal, *, endpoint_clear=None):
    """Try direct, turn/translate orderings, and lateral detours in both directions.

    Four waypoints per route keep execution allocation fixed. This finite local
    search deliberately reports failure if no checked route is found.
    """
    chosen = goal[:, None].expand(-1, 4, -1).clone()
    found = torch.zeros(len(rows), device=start.device, dtype=torch.bool)
    route_index = torch.full((len(rows),), -1, device=start.device, dtype=torch.long)
    if endpoint_clear is None:
        endpoint_clear = checker.clear(rows, goal, sampling_margin=ROUTE_SAMPLING_RESOLUTION_M/2)
    # Every route contains the initial pose with this same sampling padding.
    # Opted-in real-start departures are certified on the complete timed route.
    start_clear = checker.clear(rows, start, sampling_margin=ROUTE_SAMPLING_RESOLUTION_M/2)
    if getattr(checker, 'allow_initial_contact', False):
        start_clear = torch.isfinite(start).all(-1)
    delta = goal[:, :2] - start[:, :2]
    heading = torch.atan2(delta[:, 1], delta[:, 0])
    tangent = torch.stack((-heading.sin(), heading.cos()), -1)
    for variant in range(9):
        active = torch.where(endpoint_clear & start_clear & ~found)[0]
        if not len(active):
            break
        a, b = start[active], goal[active]
        route = b[:, None].expand(-1, 4, -1).clone()
        if variant == 1:  # translate first, then turn
            route[:, 0, 2] = a[:, 2]
        elif variant == 2:  # turn first, then translate
            route[:, 0, :2] = a[:, :2]
        elif variant >= 3:
            # First two alternatives follow each axis at fixed initial heading.
            if variant < 5:
                corner = a[:, :2].clone()
                axis = variant - 3
                corner[:, axis] = b[:, axis]
                route[:, 0, :2] = corner
                route[:, 0, 2] = a[:, 2]
                route[:, 1, 2] = a[:, 2]
            else:
                offset = ((variant - 5) // 2 + 1) * 0.4 * (1 if variant % 2 else -1)
                shift = tangent[active] * offset
                route[:, 0] = a
                route[:, 0, :2] += shift
                route[:, 1, :2] += shift
                route[:, 1, 2] = a[:, 2]
                route[:, 2, 2] = a[:, 2]
        valid = route_is_clear(checker, rows[active], a, route)
        accepted = active[valid]
        chosen[accepted] = route[valid]
        route_index[accepted] = variant
        found[accepted] = True
    return chosen, found, {"route_variant": route_index, "endpoint_clear": endpoint_clear}


@planning_precision
def search_pose_routes(checker, rows, start, goal, *, max_nodes=256, capacity=64,
                       goal_candidates=None, goal_candidate_mask=None):
    """Batched bidirectional SE(2) search with fully checked connecting edges.

    Samples are relative to each start/goal box. Every admitted edge uses the
    same full-robot sweep as the local planner, including its clearance margin.
    """
    count = len(rows)
    routes = goal[:, None].expand(-1, capacity, -1).clone()
    found = torch.zeros(count, dtype=torch.bool, device=start.device)
    feasible = checker.clear(rows, start, sampling_margin=ROUTE_SAMPLING_RESOLUTION_M/2)
    if getattr(checker, 'allow_initial_contact', False):
        feasible = torch.isfinite(start).all(-1)
    pool = goal[:,None] if goal_candidates is None else goal_candidates.to(start)
    if not 0<pool.shape[1]<max_nodes:
        raise ValueError('Goal forest must leave space for search expansion')
    mask = (torch.ones(pool.shape[:2],device=start.device,dtype=torch.bool)
            if goal_candidate_mask is None else goal_candidate_mask.clone())
    owner,column = torch.where(mask)
    mask[owner,column] &= checker.clear(rows[owner],pool[owner,column],
        sampling_margin=ROUTE_SAMPLING_RESOLUTION_M/2)
    goal_counts = mask.sum(-1)
    feasible &= goal_counts>0
    order = (~mask).long().argsort(dim=-1,stable=True)
    pool = pool.gather(1,order[...,None].expand(-1,-1,3))
    roots = torch.stack((start, goal), 1)
    nodes = roots[:, :, None].expand(-1, -1, max_nodes, -1).clone()
    parents = torch.full((count, 2, max_nodes), -1, dtype=torch.long, device=start.device)
    sizes = torch.ones((count, 2), dtype=torch.long, device=start.device)
    nodes[:,1,:pool.shape[1]] = pool
    sizes[:,1] = goal_counts
    connections = torch.full_like(sizes, -1)
    # A long robot may need to leave the direct corridor before it can turn.
    padding = (2*checker.radius[rows]).clamp_min(.8)[:, None]
    live = torch.arange(pool.shape[1],device=start.device)[None]<goal_counts[:,None]
    lower = torch.minimum(start[:,:2],pool[...,:2].masked_fill(~live[...,None],float('inf')).amin(1))-padding
    upper = torch.maximum(start[:,:2],pool[...,:2].masked_fill(~live[...,None],-float('inf')).amax(1))+padding
    columns = torch.arange(max_nodes, device=start.device)
    increments = start.new_tensor([.754877666, .569840291, .438579021])
    for iteration in range(1, 2*max_nodes):
        side = iteration % 2
        other = 1-side
        active = torch.where(feasible & ~found & (sizes[:, side] < max_nodes))[0]
        if not len(active):
            if not bool((feasible & ~found).any()):
                break
            continue
        u = torch.frac(increments * iteration)
        target = (pool[active,(iteration//5)%goal_counts[active].clamp_min(1)].clone()
                  if other==1 else start[active].clone())
        if iteration % 5:
            target[:, :2] = lower[active] + u[:2] * (upper[active]-lower[active])
            target[:, 2] = wrapped_angle(start[active, 2] + (2*u[2]-1)*torch.pi)
        delta = target[:, None] - nodes[active, side]
        delta[..., 2] = wrapped_angle(delta[..., 2])
        distance = delta[..., :2].square().sum(-1) + .3*delta[..., 2].square()
        distance = distance.masked_fill(columns[None] >= sizes[active, side, None], float('inf'))
        nearest = distance.argmin(-1)
        origin = nodes[active, side, nearest]
        direction = target-origin
        direction[:, 2] = wrapped_angle(direction[:, 2])
        scale = torch.minimum(.3/direction[:, :2].norm(dim=-1).clamp_min(1e-8),
                              .35/direction[:, 2].abs().clamp_min(1e-8)).clamp_max(1)
        proposal = origin + scale[:, None]*direction
        proposal[:, 2] = wrapped_angle(proposal[:, 2])
        accepted = route_is_clear(checker, rows[active], origin, proposal[:, None])
        accepted &= direction.abs().amax(-1) > 1e-6
        owners = active[accepted]
        if not len(owners):
            continue
        last = sizes[owners, side].clone()
        nodes[owners, side, last] = proposal[accepted]
        parents[owners, side, last] = nearest[accepted]
        sizes[owners, side] += 1
        gap = nodes[owners, other] - nodes[owners, side, last, None]
        gap[..., 2] = wrapped_angle(gap[..., 2])
        metric = gap[..., :2].square().sum(-1) + .3*gap[..., 2].square()
        metric = metric.masked_fill(columns[None] >= sizes[owners, other, None], float('inf'))
        opposite = metric.argmin(-1)
        linked = route_is_clear(checker, rows[owners], nodes[owners, side, last],
                                nodes[owners, other, opposite, None])
        done = owners[linked]
        connections[done, side] = last[linked]
        connections[done, other] = opposite[linked]
        found[done] = True
    # Backtrack metadata after the parallel geometry work, never resimulate poses.
    paths, links, ends = nodes.detach().cpu(), parents.detach().cpu(), connections.cpu().tolist()
    for row, (first, second) in enumerate(ends):
        if first < 0:
            continue
        prefix, suffix = [], []
        while first > 0 and len(prefix) < capacity:
            prefix.append(paths[row, 0, first])
            first = int(links[row, 0, first])
        while second >= 0 and len(suffix) < capacity:
            suffix.append(paths[row, 1, second])
            second = int(links[row, 1, second])
        path = list(reversed(prefix)) + suffix
        if first != 0 or second != -1 or len(path) > capacity:
            found[row] = False
            continue
        # The forest can end at any sampled goal, including its held padding.
        routes[row] = path[-1].to(start.device)
        routes[row, :len(path)] = torch.stack(path).to(start.device)
    if getattr(checker, 'allow_initial_contact', False):
        accepted = torch.where(found)[0]
        if len(accepted):
            found[accepted] &= route_is_clear(checker, rows[accepted], start[accepted], routes[accepted])
    return routes, found


@planning_precision
def sample_pose_routes(checker, rows, start, sampler, *, max_attempts=50, route_acceptor=None,
                       eligible=None, max_route_attempts=None):
    """Bound sampled goals separately from endpoint-admitted planning targets."""
    if max_attempts < 1 or (max_route_attempts is not None and max_route_attempts < 1):
        raise ValueError('Sampling and route budgets must be positive')
    goals = start.clone()
    routes = start[:, None].expand(-1, 64, -1).clone()
    found = torch.zeros(len(rows), device=start.device, dtype=torch.bool)
    eligible = (torch.ones_like(found) if eligible is None
                else torch.as_tensor(eligible, device=start.device, dtype=torch.bool))
    if eligible.shape != found.shape:
        raise ValueError('Route eligibility must match the environment rows')
    attempts = torch.zeros(len(rows), device=start.device, dtype=torch.long)
    route_attempts = torch.zeros_like(attempts)
    variants = torch.full_like(attempts, -1)
    endpoint_rejections = torch.zeros_like(attempts)
    selected_metadata = {}
    search_goals = start[:,None].expand(-1,max_attempts,-1).clone()
    search_candidates = torch.zeros((len(rows),max_attempts),device=start.device,dtype=torch.bool)
    search_metadata = {}
    evaluated = torch.zeros_like(search_candidates)
    route_evaluated = torch.zeros_like(search_candidates)
    route_valid = torch.zeros_like(search_candidates)
    fallback_valid = torch.zeros_like(search_candidates)
    fallback_evaluated = torch.zeros_like(search_candidates)
    selected_sample = torch.full_like(attempts, -1)
    for attempt in range(max_attempts):
        available = ~found & eligible
        if max_route_attempts is not None:
            available &= route_attempts < max_route_attempts
        pending = torch.where(available)[0]
        if not len(pending):
            break
        goal, metadata = sampler(pending, attempt)
        # CAD dimensions can originate as float64; check and store the same
        # representable pose as the robot state and command trajectory.
        goal = goal.to(start)
        metadata = {**metadata, "requested_pose": goal}
        if max_route_attempts is None:
            route, valid, detail = plan_pose_routes(checker, rows[pending], start[pending], goal)
        else:
            endpoint_clear = checker.clear(rows[pending], goal,
                sampling_margin=ROUTE_SAMPLING_RESOLUTION_M/2)
            admitted = torch.where(endpoint_clear)[0]
            route = goal[:, None].expand(-1, 4, -1).clone()
            valid = torch.zeros_like(endpoint_clear)
            detail = dict(endpoint_clear=endpoint_clear,
                          route_variant=torch.full_like(pending, -1))
            if len(admitted):
                planned, okay, info = plan_pose_routes(checker, rows[pending[admitted]],
                    start[pending[admitted]], goal[admitted],
                    endpoint_clear=endpoint_clear[admitted])
                route[admitted], valid[admitted] = planned, okay
                detail['route_variant'][admitted] = info['route_variant']
        route_attempts[pending] += detail['endpoint_clear'].long()
        if route_acceptor is not None and valid.any():
            candidate_rows = torch.where(valid)[0]
            valid = valid.clone()
            valid[candidate_rows] = route_acceptor(
                pending[candidate_rows], goal[candidate_rows], route[candidate_rows])
        attempts[pending] += 1
        endpoint_rejections[pending] += (~detail["endpoint_clear"]).long()
        evaluated[pending, attempt] = True
        route_evaluated[pending, attempt] = detail['endpoint_clear']
        route_valid[pending, attempt] = valid
        accepted = pending[valid]
        selected_sample[accepted] = attempt
        goals[accepted] = goal[valid]
        routes[accepted] = goal[valid, None]
        routes[accepted, :4] = route[valid]
        variants[accepted] = detail["route_variant"][valid]
        found[accepted] = True
        search_goals[pending,attempt] = goal
        search_candidates[pending,attempt] = detail['endpoint_clear']
        for name, value in metadata.items():
            if name not in selected_metadata:
                selected_metadata[name] = value.new_zeros((len(rows), *value.shape[1:]))
            selected_metadata[name][pending] = value
            if name not in search_metadata:
                search_metadata[name] = value.new_zeros((len(rows),max_attempts,*value.shape[1:]))
            search_metadata[name][pending,attempt] = value
    pending = torch.where(~found & eligible & search_candidates.any(-1))[0]
    if len(pending):
        fallback_evaluated[pending] = search_candidates[pending]
        first = search_candidates[pending].long().argmax(-1)
        route, valid = search_pose_routes(checker, rows[pending], start[pending],search_goals[pending,first],
            goal_candidates=search_goals[pending],goal_candidate_mask=search_candidates[pending])
        if route_acceptor is not None and valid.any():
            candidate_rows = torch.where(valid)[0]
            valid = valid.clone()
            valid[candidate_rows] = route_acceptor(
                pending[candidate_rows], route[candidate_rows,-1], route[candidate_rows])
        accepted = pending[valid]
        routes[accepted], goals[accepted] = route[valid],route[valid,-1]
        found[accepted] = True
        variants[accepted] = 9
        difference = search_goals[accepted]-goals[accepted,None]
        difference[...,2] = wrapped_angle(difference[...,2])
        choice = difference.square().sum(-1).masked_fill(~search_candidates[accepted],float('inf')).argmin(-1)
        for name, value in search_metadata.items():
            selected_metadata[name][accepted] = value[accepted,choice]
        selected_sample[accepted] = choice
        fallback_valid[accepted, choice] = True
    from gr00t.rl.data_collection.planning import record_search
    record_search(rows=rows, parameters={"base_pose_world_xy_yaw_rad": search_goals,
                  **search_metadata}, checks={"endpoint_clear": search_candidates,
                  "direct_route_and_downstream_valid": route_valid, "fallback_route_valid": fallback_valid},
                  evaluated={"endpoint_clear": evaluated, "direct_route_and_downstream_valid": route_evaluated,
                             "fallback_route_valid": fallback_evaluated},
                  selected_index=selected_sample,
                  policy="first_valid_sample_then_search_route_to_sampled_endpoints")
    return (
        goals,
        routes,
        found,
        {
            **selected_metadata,
            "planning_valid": found,
            "sampling_attempts": attempts,
            "route_planning_attempts": route_attempts,
            "route_variant": variants,
            "endpoint_rejections": endpoint_rejections,
            "initial_pose_clear": checker.clear(rows, start),
        },
    )
