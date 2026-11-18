"""Task-independent passive joint-space trajectory prediction and search."""

import torch

from gr00t.rl.robot_control.precision import planning_precision, published_tensor
from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
from gr00t.rl.robot_control.path_acceptance import contact_departure


@planning_precision
def plan_joint_path(state, goal, limits, collision, geometry, dt, *, points, mask,
                    aperture, carrying, capacity, route_presets, clearance_m=0.006,
                    physical_limits=None, allow_goal_adjustment=False):
    """Search joint routes to goal with the base fixed at root_states.

    route_presets is the caller's pair of intermediate joint poses. points/mask
    describe an optional payload already expressed in the EE frame; carrying
    enables that query. Collision adapters own arm/jaw geometry. Return joint
    commands, FK EE path, validity and diagnostics. Existing search, timing,
    physical-limit and inherited-contact rules are preserved. Goal adjustment
    remains opt-in; no actors or simulation state are changed.
    """
    options = dict(points=points, mask=mask, aperture=aperture, carrying=carrying,
                   capacity=capacity, physical_limits=physical_limits,
                   route_presets=route_presets, clearance_m=clearance_m)
    commands, path, valid, report = _plan_preset_candidates(
        state, goal, limits, collision, geometry, dt, **options
    )
    pending = torch.where(~valid)[0]
    if not len(pending):
        return commands, path, valid, report
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid

    local = {key: value[pending] for key, value in state.items()}
    start = local["arm_joint_positions"]
    # Raise before changing heading; tuck slightly if the arm is near full reach.
    offsets = start.new_tensor([
        [.05, .05, 0], [.10, .10, 0], [.15, .15, 0], [.20, .20, 0],
        [.25, .25, 0], [.15, .10, .05], [.20, .15, .05], [.25, .20, .10],
    ])
    count, choices = len(pending), len(offsets)
    owner = torch.arange(count, device=start.device).repeat_interleave(choices)
    roots = local["root_states"]
    start_position, start_rotation, _ = b2z1_gripper_pose_and_jacobian(
        roots[:, :3], roots[:, [4, 5, 6, 3]], start
    )
    end_position, end_rotation, _ = b2z1_gripper_pose_and_jacobian(
        roots[:, :3], roots[:, [4, 5, 6, 3]], goal[pending]
    )
    start_orientation = _matrix_to_quaternion_wxyz(start_rotation)
    end_orientation = _matrix_to_quaternion_wxyz(end_rotation)
    pos = start_position[owner].clone()
    radial = pos[:, :2] - roots[owner, :2]
    radial /= radial.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    pos[:, :2] -= radial * offsets[:, 2].repeat(count)[:, None]
    pos[:, 2] += offsets[:, 0].repeat(count)
    end = end_position[owner].clone()
    end[:, 2] += offsets[:, 1].repeat(count)
    targets = torch.stack((pos, end), 1)
    orientations = torch.stack((start_orientation[owner], end_orientation[owner]), 1)
    # Both sides of the heading change stay above obstacles. Descend onto the
    # final preset only after reaching its horizontal station.
    seeds = torch.stack((start[owner], goal[pending][owner]), 1).flatten(0, 1)
    solved = solve_pose_grid(targets.reshape(-1, 1, 3),
                             orientations.reshape(-1, 1, 4),
                             roots[owner].repeat_interleave(2, 0),
                             seeds, limits)
    exact = solved.exact.reshape(count, choices, 2)
    elevated = torch.nan_to_num(solved.arm_joint_positions.to(start.dtype))
    elevated = elevated.reshape(count, choices, 2, 6)
    first = start[:, None, None].expand(-1, choices, 1, -1)
    last = goal[pending, None, None].expand(-1, choices, 1, -1)
    paired_nodes = torch.cat((first, elevated, last), 2)
    turned = elevated[:, :, 0].clone()
    turned[..., 0] = goal[pending, None, 0]
    turned_nodes = torch.stack((first[:, :, 0], elevated[:, :, 0], turned, last[:, :, 0]), 2)
    # FK-native elbow retraction can clear a basket even where a strictly
    # vertical constant-orientation inverse has no solution.
    elbow = start.new_zeros(8, 6)
    elbow[:, 1:4] = start.new_tensor([
        [.2, -.4, .2], [.4, -.8, .4], [.6, -1.2, .6],
        [-.2, .4, -.2], [-.4, .8, -.4], [-.6, 1.2, -.6],
        [0, -.3, .3], [0, .3, -.3],
    ])
    tucked = start[:, None] + elbow
    tuck_turn = tucked.clone()
    tuck_turn[..., 0] = goal[pending, None, 0]
    tucked_nodes = torch.stack((first[:, :, 0], tucked, tuck_turn, last[:, :, 0]), 2)
    tuck_valid = ((tucked >= limits[:, 0]) & (tucked <= limits[:, 1])).all(-1)
    nodes = torch.cat((turned_nodes, paired_nodes, tucked_nodes), 1)
    reachable = torch.cat((exact[..., 0], exact.all(-1), tuck_valid), -1)
    choices = nodes.shape[1]
    extra_commands, extra_path, found, extra = _plan_preset_candidates(
        local, goal[pending], limits, collision, geometry.select(pending), dt,
        points=points[pending], mask=mask[pending], aperture=aperture[pending],
        carrying=carrying, capacity=capacity, physical_limits=physical_limits,
        route_presets=route_presets, clearance_m=clearance_m,
        waypoints=nodes, candidate_mask=reachable,
    )
    accepted = pending[found]
    commands[accepted] = extra_commands[found]
    for original, replacement in zip(path, extra_path, strict=True):
        original[accepted] = replacement[found]
    valid[accepted] = True
    for key in ("candidate_feasible", "joint_space_reachability"):
        padding = torch.zeros(len(valid), choices, device=start.device, dtype=torch.bool)
        padding[pending] = extra[key]
        report[key] = torch.cat((report[key], padding), -1)
    report["clearance_pose_reachable"] = torch.zeros(
        len(valid), choices, device=start.device, dtype=torch.bool
    )
    report["clearance_pose_reachable"][pending] = reachable
    for key in ("candidate_start_clearance_m", "candidate_end_clearance_m",
                "candidate_minimum_clearance_m"):
        extra_values = start.new_full((len(valid), choices), torch.nan)
        extra_values[pending] = extra[key]
        report["clearance_" + key] = extra_values
    report["clearance_route_used"] = torch.zeros_like(valid)
    report["clearance_route_used"][accepted] = True
    report["selected_route"][accepted] = extra["selected_route"][found] + 4
    report["minimum_scene_clearance_m"][accepted] = extra["minimum_scene_clearance_m"][found]
    result = _local_preset_fallback(
        state, goal, limits, collision, geometry, dt, (commands, path, valid, report), **options
    )
    if allow_goal_adjustment:
        return _adjusted_preset_fallback(state, goal, limits, collision, geometry, dt, result,
                                         **options)
    return result


def _adjusted_preset_fallback(state, goal, limits, collision, geometry, dt, initial, *,
                              points, mask, aperture, carrying, capacity, route_presets, clearance_m=0.006,
                              physical_limits=None):
    """Use a nearby carry preset only after every nominal route was rejected.

    Empty-arm final middle reset never enables this option. Full target-hull and
    arm checks remain in force; the selected measured-joint goal is explicit.
    """
    commands, path, valid, report = initial
    pending = torch.where(~valid)[0]
    if not len(pending):
        return initial
    shift = goal.new_zeros(8, 6)
    shift[:, 1:4] = goal.new_tensor([
        [-.15, 0, .15], [.15, 0, -.15], [-.30, 0, .30], [.30, 0, -.30],
        [0, -.15, .15], [0, .15, -.15], [-.15, .15, 0], [.15, -.15, 0],
    ])
    owners = pending.repeat_interleave(len(shift))
    local = {key: value[owners] for key, value in state.items()}
    goals = goal[owners] + shift.repeat(len(pending), 1)
    scene = geometry.select(owners)
    options = dict(points=points[owners], mask=mask[owners], aperture=aperture[owners],
                   carrying=carrying, capacity=capacity, physical_limits=physical_limits,
                   route_presets=route_presets, clearance_m=clearance_m)
    candidate = _plan_preset_candidates(local, goals, limits, collision, scene, dt, **options)
    # A colliding terminal pose cannot be rescued by searching more routes.
    ends = candidate[3]["candidate_end_clearance_m"].amax(-1)
    in_limits = ((goals >= limits[:, 0]) & (goals <= limits[:, 1])).all(-1)
    search = torch.where(~candidate[2] & (ends >= clearance_m) & in_limits)[0]
    if len(search):
        additional = plan_joint_path(
            {key: value[search] for key, value in local.items()}, goals[search], limits,
            collision, scene.select(search), dt,
            points=options["points"][search], mask=options["mask"][search],
            aperture=options["aperture"][search], carrying=carrying, capacity=capacity,
            physical_limits=physical_limits,
            route_presets=route_presets, clearance_m=clearance_m,
        )
        good = search[additional[2]]
        candidate[0][good] = additional[0][additional[2]]
        for original, replacement in zip(candidate[1], additional[1], strict=True):
            original[good] = replacement[additional[2]]
        candidate[2][good] = True
        candidate[3]["minimum_scene_clearance_m"][good] = additional[3][
            "minimum_scene_clearance_m"
        ][additional[2]]
    feasible = candidate[2].reshape(len(pending), len(shift))
    score = shift.abs().amax(-1).expand(len(pending), -1)
    best = score.masked_fill(~feasible, torch.inf).argmin(-1)
    found = feasible.any(-1)
    selected = torch.arange(len(pending), device=goal.device)[found] * len(shift) + best[found]
    accepted = pending[found]
    commands[accepted] = candidate[0][selected]
    for original, replacement in zip(path, candidate[1], strict=True):
        original[accepted] = replacement[selected]
    valid[accepted] = True
    report["nominal_goal_joint_rad"] = goal.clone()
    report["goal_adjustment_rad"] = torch.zeros_like(goal)
    report["goal_adjustment_rad"][accepted] = shift[best[found]]
    report["goal_joint_rad"] = report["goal_joint_rad"].clone()
    report["goal_joint_rad"][accepted] = goals[selected]
    report["minimum_scene_clearance_m"][accepted] = candidate[3][
        "minimum_scene_clearance_m"
    ][selected]
    report["goal_variant_feasible"] = torch.zeros(
        len(valid), len(shift), device=goal.device, dtype=torch.bool
    )
    report["goal_variant_feasible"][pending] = feasible
    return commands, path, valid, report


def _local_preset_fallback(state, goal, limits, collision, geometry, dt, initial, *,
                           points, mask, aperture, carrying, capacity, route_presets, clearance_m=0.006,
                           physical_limits=None):
    """Try yaw-before-fold and small contact-preserving elbow/wrist changes."""
    commands, path, valid, report = initial
    ref = state["arm_joint_positions"]
    simple = ref.new_zeros(3, 6)
    simple[:, 3] = ref.new_tensor([0, -.175, .175])
    grid = torch.cartesian_prod(ref.new_tensor([-.4, -.2, 0, .2, .4]),
                               ref.new_tensor([-.4, -.2, 0, .2, .4]),
                               ref.new_tensor([-.175, 0, .175]))
    elbow = ref.new_zeros(len(grid), 6)
    elbow[:, 1:3] = grid[:, :2]
    elbow[:, 3] = -grid[:, :2].sum(-1) + grid[:, 2]
    for delta in (simple, elbow):
        pending = torch.where(~valid)[0]
        if not len(pending):
            break
        local = {key: value[pending] for key, value in state.items()}
        start = local["arm_joint_positions"]
        middle = start[:, None] + delta
        turn = middle.clone()
        turn[..., 0] = goal[pending, None, 0]
        nodes = torch.stack((start[:, None].expand_as(middle), middle, turn,
                             goal[pending, None].expand_as(middle)), 2)
        admissible = ((middle >= limits[:, 0]) & (middle <= limits[:, 1])).all(-1)
        extra_commands, extra_path, found, extra = _plan_preset_candidates(
            local, goal[pending], limits, collision, geometry.select(pending), dt,
            points=points[pending], mask=mask[pending], aperture=aperture[pending],
            carrying=carrying, capacity=capacity, physical_limits=physical_limits,
            route_presets=route_presets, clearance_m=clearance_m,
            waypoints=nodes, candidate_mask=admissible,
        )
        accepted = pending[found]
        commands[accepted] = extra_commands[found]
        for original, replacement in zip(path, extra_path, strict=True):
            original[accepted] = replacement[found]
        valid[accepted] = True
        offset = report["candidate_feasible"].shape[-1]
        for key in ("candidate_feasible", "joint_space_reachability"):
            padding = torch.zeros(len(valid), len(delta), device=ref.device, dtype=torch.bool)
            padding[pending] = extra[key]
            report[key] = torch.cat((report[key], padding), -1)
        report.setdefault("local_turn_route_used", torch.zeros_like(valid))[accepted] = True
        report["selected_route"][accepted] = extra["selected_route"][found] + offset
        report["minimum_scene_clearance_m"][accepted] = extra["minimum_scene_clearance_m"][found]
    return commands, path, valid, report


def _plan_preset_candidates(
    state,
    goal,
    limits,
    collision,
    geometry,
    dt,
    *,
    points,
    mask,
    aperture,
    carrying,
    capacity,
    physical_limits=None,
    waypoints=None,
    candidate_mask=None,
    route_presets,
    clearance_m=0.006,
):
    """Pool joint-space routes via deployed presets; FK guarantees reachability.

    Four route alternatives and all environments are evaluated together. The
    loops construct a fixed waypoint bank, never solve individual environments.
    """
    start = state["arm_joint_positions"]
    count = len(start)
    middle = route_presets[0].to(start).expand_as(start)
    front = route_presets[1].to(start).expand_as(start)
    if waypoints is None:
        waypoints = torch.stack(
            (
                torch.stack((start, goal, goal, goal), 1),
                torch.stack((start, middle, goal, goal), 1),
                torch.stack((start, front, goal, goal), 1),
                torch.stack((start, middle, front, goal), 1),
            ),
            1,
        )
    # <=0.05rad over the deployed joint ranges, including every waypoint endpoint.
    phase = torch.linspace(0, 1, 129, device=start.device, dtype=start.dtype)
    segments = waypoints[:, :, :-1, None] + phase[None, None, None, :, None] * (
        waypoints[:, :, 1:, None] - waypoints[:, :, :-1, None]
    )
    grid = published_tensor(segments.flatten(2, 3))
    choices, length = grid.shape[1:3]
    owner = torch.arange(count, device=start.device).repeat_interleave(choices)
    joints = grid.flatten(0, 1)
    roots = state["root_states"][owner, None].expand(-1, length, -1)
    p, rot, _ = b2z1_gripper_pose_and_jacobian(
        roots[..., :3].reshape(-1, 3),
        roots[..., [4, 5, 6, 3]].reshape(-1, 4),
        joints.reshape(-1, 6),
    )
    p = p.reshape(-1, length, 3)
    q = _matrix_to_quaternion_wxyz(rot).reshape(-1, length, 4)
    scene = geometry.select(owner)
    gap = collision.clearance(
        scene, roots, joints, include_gripper=False, maximum_distance_m=clearance_m + 0.0001
    )
    gripper = collision.gripper_pose_clearance(
        scene,
        p,
        q,
        aperture[owner, None].expand(-1, length),
        maximum_distance_m=clearance_m + 0.0001,
    )
    gaps = [gap, gripper]
    if carrying:
        gaps.append(
            scene.rigid_surface_clearance(
                p,
                q,
                points[owner],
                local_point_mask=mask[owner],
                maximum_distance_m=clearance_m + 0.0001,
            ),
        )
    gap = torch.stack(gaps).amin(0)
    active = torch.ones_like(gap, dtype=torch.bool)
    # The geometric grid is not a control-rate trajectory. Map each node to
    # the same rest-to-rest joint timing used below, rather than counting nodes.
    travel = (joints[:, 1:]-joints[:, :-1]).abs().amax(-1) / .6
    timeline = torch.cat((travel.new_zeros(len(travel), 1), travel.cumsum(-1)), -1)
    phase = timeline / timeline[:, -1:].clamp_min(1e-12)
    low, high = torch.zeros_like(phase), torch.ones_like(phase)
    for _ in range(24):
        mid = (low+high)/2
        smooth = mid.pow(3)*(10+mid*(-15+6*mid))
        low, high = torch.where(smooth < phase, mid, low), torch.where(smooth < phase, high, mid)
    duration = (1.875*timeline[:, -1:]/dt).ceil().clamp_min(1)*dt
    sample_times = (low+high)/2*duration
    sample_times[:, 0] = 0
    clear = torch.ones(len(joints), device=joints.device, dtype=torch.bool)
    for distances in gaps:
        clear &= contact_departure(distances, active, dt, sample_times_s=sample_times,
                                    endpoint_clearance_m=clearance_m)
    physical_limits = limits if physical_limits is None else physical_limits
    from gr00t.rl.robot_control.path_acceptance import PHYSICAL_JOINT_TOLERANCE_RAD

    # Preserve measured joints. The numerical stop tolerance is shared with
    # predecessor terminal acceptance; an inherited excess cannot grow.
    excess = torch.maximum(physical_limits[:, 0] - joints,
                           joints - physical_limits[:, 1]).clamp_min(0)
    inherited = excess[:, :1]
    in_limits = (torch.isfinite(joints).all(dim=(-1, -2))
                 & (excess <= torch.minimum(
                     torch.maximum(inherited, excess.new_tensor(1e-6)),
                     excess.new_tensor(PHYSICAL_JOINT_TOLERANCE_RAD)
                 )).all(dim=(-1, -2)))
    # Permit the measured physical-stop start to move into the IK margin.
    # Every later prescribed waypoint and the final preset stay inside it.
    safe_waypoints = (
        (waypoints[:, :, 1:] >= limits[:, 0]) & (waypoints[:, :, 1:] <= limits[:, 1])
    ).all(dim=(-1, -2))
    in_limits &= safe_waypoints.reshape(-1)
    feasible = (clear & in_limits).reshape(count, choices)
    if candidate_mask is not None:
        feasible &= candidate_mask
    cost = (grid[:, :, 1:] - grid[:, :, :-1]).abs().amax(-1).sum(-1)
    best = cost.masked_fill(~feasible, torch.inf).argmin(-1)
    selected = torch.arange(count, device=start.device) * choices + best
    nodes = joints[selected]
    delta = (nodes[:, 1:] - nodes[:, :-1]).abs().amax(-1)
    times = torch.cat((delta.new_zeros(count, 1), (delta / 0.6).cumsum(-1)), -1)
    lengths = (1.875 * times[:, -1] / dt).ceil().long().clamp_min(1) + 1
    valid = feasible.any(-1) & (lengths <= capacity)
    lengths = lengths.clamp(2, capacity)
    indices = torch.arange(capacity, device=start.device)[None]
    t = (indices.to(start.dtype) / (lengths[:, None] - 1)).clamp_max(1)
    smooth = t.pow(3) * (10 + t * (-15 + 6 * t))
    queries = times[:, -1:] * smooth
    right = torch.searchsorted(times.contiguous(), queries.contiguous(), right=True).clamp(
        1, length - 1
    )
    left = right - 1
    fraction = (queries - times.gather(1, left)) / (
        times.gather(1, right) - times.gather(1, left)
    ).clamp_min(1e-8)
    a = nodes.gather(1, left[..., None].expand(-1, -1, 6))
    b = nodes.gather(1, right[..., None].expand(-1, -1, 6))
    commands = a + fraction[..., None] * (b - a)
    commands = torch.where((indices >= lengths[:, None] - 1)[..., None], goal[:, None], commands)
    commands[:, 0] = start
    commands = published_tensor(commands)
    root = state["root_states"][:, None].expand(-1, capacity, -1)
    p, rot, _ = b2z1_gripper_pose_and_jacobian(
        root[..., :3].reshape(-1, 3),
        root[..., [4, 5, 6, 3]].reshape(-1, 4),
        commands.reshape(-1, 6),
    )
    path = (
        p.reshape(count, capacity, 3),
        _matrix_to_quaternion_wxyz(rot).reshape(count, capacity, 4),
        lengths,
    )
    return (
        commands,
        path,
        valid,
        {
            "candidate_feasible": feasible,
            "candidate_start_clearance_m": gap[:, 0].reshape(count, choices),
            "candidate_end_clearance_m": gap[:, -1].reshape(count, choices),
            "candidate_minimum_clearance_m": gap.amin(-1).reshape(count, choices),
            "selected_route": best,
            "joint_space_reachability": in_limits.reshape(count, choices),
            "goal_joint_rad": goal,
            "initial_joint_margin_rad": torch.minimum(
                start - limits[:, 0], limits[:, 1] - start
            ).amin(-1),
            "minimum_scene_clearance_m": gap.amin(-1)
            .reshape(count, choices)
            .gather(1, best[:, None])[:, 0],
        },
    )


