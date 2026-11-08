"""GPU pick/place state, carried geometry and existing pregrasp route reuse."""

import torch
from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz

from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.envs.door.b2z1_reset_geometry import b2z1_gripper_pose_and_jacobian
from gr00t.rl.pick.basket import BasketGeometry
from gr00t.rl.pick.batched_geometry import BatchedCompositeGeometry, BatchedSceneGeometry
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M, path_clearance_with_escape
from gr00t.rl.pick.grasp_rules import asset_rule_support, grasp_orientation, placement_profile
from gr00t.rl.pick.scene_object_geometry import bind_rigid_frames
from gr00t.rl.pick.stages import PickStage
from gr00t.rl.pick.task_config import BACK_PRESET, FRONT_PRESET, MIDDLE_PRESET

JOINT_STAGES = (PickStage.PREPARE_BASKET, PickStage.TRANSFER_PRESET, PickStage.RETURN_MIDDLE)
CARRY_STAGES = (PickStage.TRANSFER_PRESET, PickStage.MOVE_TO_PLACE)


def held_points(state, points):
    inverse = state["ee_orn"].clone()
    inverse[:, 1:] *= -1
    world = _quat_rotate(state["object_state"][:, None, 3:7], points)
    return _quat_rotate(
        inverse[:, None], world + state["object_state"][:, None, :3] - state["ee_pos"][:, None]
    )


def release_ee_height(
    surface, object_bottom_offset, orientation, closing_sweep_points, object_height
):
    """Drop >=4cm and leave settled objects below the entire closing sweep."""
    jaw_bottom = _quat_rotate(orientation[:, None], closing_sweep_points)[..., 2].amin(-1)
    return surface + torch.maximum(
        0.04 - object_bottom_offset, object_height + GRASP_CLEARANCE_M + 0.0002 - jaw_bottom
    )


def release_pose(state, held, mask, destination, surface, orientation, collision, offsets=None):
    """Convert desired object landing centre into a safe physical EE release pose."""
    world = _quat_rotate(orientation[:, None], held)
    inverse = state["ee_orn"].clone()
    inverse[:, 1:] *= -1
    center_local = _quat_rotate(inverse, state["object_state"][:, :3] - state["ee_pos"])
    center_offset = _quat_rotate(orientation, center_local)
    bottom = world[..., 2].masked_fill(~mask, torch.inf).amin(-1)
    end = destination - center_offset
    if offsets is not None:
        end[:, :2] += offsets
    if not hasattr(collision, "_release_closing_sweep"):
        fixed, moving = collision._gripper_local_surfaces(end)
        # Reuse the physical jaw rotation from gripper_closing_clearance. A
        # shared local cloud covers every aperture without per-environment work.
        delta = torch.linspace(0, torch.pi / 3, 33, device=end.device, dtype=end.dtype)
        rotation = torch.stack(((delta / 2).cos(), delta * 0, (delta / 2).sin(), delta * 0), -1)
        swept = _quat_rotate(rotation[:, None], moving[None]).flatten(0, 1)
        collision._release_closing_sweep = torch.cat((fixed, swept))
    top = world[..., 2].masked_fill(~mask, -torch.inf).amax(-1)
    end[:, 2] = release_ee_height(
        surface,
        bottom,
        orientation,
        collision._release_closing_sweep,
        torch.where(
            _quat_rotate(orientation, orientation.new_tensor([1, 0, 0]))[:, 2].abs() < 0.7,
            0.0,
            top - bottom,
        ),
    )
    return end, world


class CarriedCollision:
    """Same roadmap, checking the measured aperture and carried hull together."""

    def __init__(self, collision, points, mask, aperture):
        self.collision, self.points, self.mask, self.aperture = collision, points, mask, aperture

    def gripper_clearance(self, geometry, positions, orientations, **options):
        points, mask, aperture = (
            (geometry.carried_points, geometry.carried_mask, geometry.aperture)
            if isinstance(geometry, CarriedScene)
            else (self.points, self.mask, self.aperture)
        )
        jaws = self.collision.gripper_pose_clearance(
            geometry,
            positions,
            orientations,
            aperture[:, None].expand(positions.shape[:2]),
            **options,
        )
        obj = geometry.rigid_surface_clearance(
            positions, orientations, points, local_point_mask=mask, **options
        )
        return torch.minimum(jaws, obj)


class CarriedScene:
    """Keep row-owned carried hulls aligned through roadmap edge expansion."""

    def __init__(self, scene, points, mask, aperture):
        self.scene, self.carried_points, self.carried_mask, self.aperture = (
            scene,
            points,
            mask,
            aperture,
        )

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def select(self, rows):
        return type(self)(
            self.scene.select(rows),
            self.carried_points[rows],
            self.carried_mask[rows],
            self.aperture[rows],
        )


class TransferRuntime:
    def __init__(self, fsm, controllers):
        self.fsm = fsm
        self.to_basket = controllers[0].episode.get("task_type", "pick_external") == "pick_external"
        ref = fsm.target
        self.basket = fsm.basket or BasketGeometry.from_robot_usd(device=str(fsm.device))
        self.points, self.point_mask = asset_rule_support(
            [c.episode["asset"] for c in controllers], fsm.device
        )
        self.external = ref.new_tensor(
            [c.episode["external_support"]["object_position"] for c in controllers]
        )
        self.external_z = ref.new_tensor(
            [c.episode["external_support"]["support_z"] for c in controllers]
        )
        # Use precisely the existing external height rule on the intended
        # placement, before going to the basket. The choice survives pickup.
        identity = ref.new_zeros(fsm.num_envs, 4)
        identity[:, 0] = 1
        ground = fsm.command_compensation.ground_z
        self.external_top = (
            placement_profile(self.points, self.point_mask, self.external, identity, ground)[
                "preferred_mode"
            ]
            == 0
        )
        self.joint_paths = ref.new_zeros(fsm.num_envs, fsm.arm_path.capacity, 6)
        from gr00t.rl.auto_open.arm_model import read_arm_joint_limits
        from gr00t.rl.utils.b2z1_asset import ROBOT_URDF

        self.physical_limits = ref.new_tensor(
            read_arm_joint_limits(ROBOT_URDF, margin_rad=0).copy()
        )
        self.joint_goal = ref.new_zeros(fsm.num_envs, 6)
        self.place_goal = self.external.clone()
        self.basket_view = BatchedSceneGeometry(
            [self.basket.geometry],
            torch.zeros(fsm.num_envs, device=fsm.device, dtype=torch.long),
            ref.new_zeros(fsm.num_envs, 3),
        )
        self.geometry = None
        self.reset_joints = ref.new_zeros(fsm.num_envs, 6)

    def scene(self, coordinator, state, *, include_target=False):
        base = coordinator._external_scene_geometry(state)
        if self.fsm.basket is None:
            bind_rigid_frames(
                self.basket_view, state["root_states"][:, :3], state["root_states"][:, 3:7]
            )
        self.geometry = (
            BatchedCompositeGeometry((base, self.basket_view)) if self.fsm.basket is None else base
        )
        if not include_target:
            return self.geometry
        if include_target:
            factory = (
                coordinator.basket_geometry
                if self.fsm.basket is not None
                else coordinator.external_geometry
            )
            base, _ = factory.with_target(state)
        if self.fsm.basket is None:
            base = BatchedCompositeGeometry((base, self.basket_view))
        return base

    def preset(self, rows, stage):
        ref = self.external
        if stage == PickStage.RETURN_MIDDLE:
            return ref.new_tensor(MIDDLE_PRESET).expand(len(rows), -1)
        if stage == PickStage.PREPARE_BASKET or self.to_basket:
            return ref.new_tensor(BACK_PRESET).expand(len(rows), -1)
        return torch.where(
            self.external_top[rows, None],
            ref.new_tensor(FRONT_PRESET),
            ref.new_tensor(MIDDLE_PRESET),
        )

    def placement_supported(self, state):
        """Actual rigid support and destination membership, never an EE-only test."""
        fsm = self.fsm
        pose = state["object_state"]
        world = _quat_rotate(pose[:, None, 3:7], self.points) + pose[:, None, :3]
        if self.to_basket:
            root = state["root_states"]
            inverse = root[:, 3:7].clone()
            inverse[:, 1:] *= -1
            local = _quat_rotate(inverse[:, None], world - root[:, None, :3])
            lo = local.masked_fill(~self.point_mask[..., None], torch.inf).amin(1)
            hi = local.masked_fill(~self.point_mask[..., None], -torch.inf).amax(1)
            height, normal = self.basket.support((lo[:, :2] + hi[:, :2]) / 2)
            inside = (
                (lo[:, :2] >= self.basket.floor_lower[:2] - 0.002)
                & (hi[:, :2] <= self.basket.floor_upper[:2] + 0.002)
            ).all(-1)
            return inside & (normal > 0.97) & ((lo[:, 2] - height).abs() < 0.015)
        if self.geometry is None:
            return torch.zeros(fsm.num_envs, device=fsm.device, dtype=torch.bool)
        from gr00t.rl.pick.support_surfaces import same_support_instance, support_rays

        bottom = world[..., 2].masked_fill(~self.point_mask, torch.inf).amin(-1)
        start = pose[:, :3].clone()
        end = start.clone()
        end[:, 2] = fsm.command_compensation.ground_z - 0.20
        hit, normal, _ = support_rays(self.geometry, start, end)
        actual_id = self.geometry.last_hit_support_ids.clone()
        actual_labels = self.geometry.last_hit_types.clone()
        intended_start = self.external.clone()
        intended_start[:, 2] = self.external_z + 0.20
        intended_end = intended_start.clone()
        intended_end[:, 2] = end[:, 2]
        intended_hit, intended_normal, _ = support_rays(self.geometry, intended_start, intended_end)
        intended_id = self.geometry.last_hit_support_ids
        same_support = same_support_instance(
            actual_id, intended_id, actual_labels, self.geometry.last_hit_types,
            hit, intended_hit, normal, intended_normal,
        )
        return (
            ((pose[:, :2] - self.external[:, :2]).norm(dim=-1) < 0.08)
            & ((bottom - hit[:, 2]).abs() < 0.015)
            & (normal[:, 2] > 0.97)
            & same_support
        )


def plan_preset_batch(state, goal, limits, collision, geometry, dt, *, points, mask,
                      aperture, carrying, capacity, physical_limits=None,
                      allow_goal_adjustment=False):
    """Try ordinary presets, then pool lifted/tucked clearance routes for rejected rows."""
    options = dict(points=points, mask=mask, aperture=aperture, carrying=carrying,
                   capacity=capacity, physical_limits=physical_limits)
    commands, path, valid, report = _plan_preset_candidates(
        state, goal, limits, collision, geometry, dt, **options
    )
    hard = limits if physical_limits is None else physical_limits
    start_allowed = ((state["arm_joint_positions"] >= hard[:, 0] - 1e-6)
                     & (state["arm_joint_positions"] <= hard[:, 1] + 1e-6)).all(-1)
    pending = torch.where(~valid & start_allowed)[0]
    if not len(pending):
        return commands, path, valid, report
    from gr00t.rl.auto_open.pose_planning import solve_pose_grid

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
    solved = solve_pose_grid(targets.reshape(-1, 1, 3).double(),
                             orientations.reshape(-1, 1, 4).double(),
                             roots[owner].repeat_interleave(2, 0).double(),
                             seeds.double(), limits.double())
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
        extra_values = torch.full((len(valid), choices), torch.nan, device=start.device)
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
                              points, mask, aperture, carrying, capacity, physical_limits=None):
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
                   carrying=carrying, capacity=capacity, physical_limits=physical_limits)
    candidate = _plan_preset_candidates(local, goals, limits, collision, scene, dt, **options)
    # A colliding terminal pose cannot be rescued by searching more routes.
    ends = candidate[3]["candidate_end_clearance_m"].amax(-1)
    in_limits = ((goals >= limits[:, 0]) & (goals <= limits[:, 1])).all(-1)
    search = torch.where(~candidate[2] & (ends >= GRASP_CLEARANCE_M) & in_limits)[0]
    if len(search):
        additional = plan_preset_batch(
            {key: value[search] for key, value in local.items()}, goals[search], limits,
            collision, scene.select(search), dt,
            points=options["points"][search], mask=options["mask"][search],
            aperture=options["aperture"][search], carrying=carrying, capacity=capacity,
            physical_limits=physical_limits,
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
                           points, mask, aperture, carrying, capacity, physical_limits=None):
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
):
    """Pool joint-space routes via deployed presets; FK guarantees reachability.

    Four route alternatives and all environments are evaluated together. The
    loops construct a fixed waypoint bank, never solve individual environments.
    """
    start = state["arm_joint_positions"]
    count = len(start)
    middle = start.new_tensor(MIDDLE_PRESET).expand_as(start)
    front = start.new_tensor(FRONT_PRESET).expand_as(start)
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
    phase = torch.linspace(0, 1, 129, device=start.device)
    segments = waypoints[:, :, :-1, None] + phase[None, None, None, :, None] * (
        waypoints[:, :, 1:, None] - waypoints[:, :, :-1, None]
    )
    grid = segments.flatten(2, 3)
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
        scene, roots, joints, include_gripper=False, maximum_distance_m=GRASP_CLEARANCE_M + 0.0001
    )
    gripper = collision.gripper_pose_clearance(
        scene,
        p,
        q,
        aperture[owner, None].expand(-1, length),
        maximum_distance_m=GRASP_CLEARANCE_M + 0.0001,
    )
    gap = torch.minimum(gap, gripper)
    if carrying:
        held = held_points(state, points)
        gap = torch.minimum(
            gap,
            scene.rigid_surface_clearance(
                p,
                q,
                held[owner],
                local_point_mask=mask[owner],
                maximum_distance_m=GRASP_CLEARANCE_M + 0.0001,
            ),
        )
    active = torch.ones_like(gap, dtype=torch.bool)
    clear = path_clearance_with_escape(gap, p, active)
    physical_limits = limits if physical_limits is None else physical_limits
    in_limits = (
        (joints >= physical_limits[:, 0] - 1e-6) & (joints <= physical_limits[:, 1] + 1e-6)
    ).all(dim=(-1, -2))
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
    t = (indices / (lengths[:, None] - 1)).clamp_max(1).to(start.dtype)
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


def plan_place_batch(runtime, coordinator, state, rows):
    """Use the grasp orientation and pregrasp roadmap at a release destination.

    Try the central release first. Failed rows pool eight nearby alternatives,
    with the same support constraints, carried hull and reachability criteria.
    """
    from gr00t.rl.pick.planning import retime_grasp_approach_batch
    from gr00t.rl.pick.pregrasp_path import plan_pregrasp_path
    from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path

    fsm = runtime.fsm
    env = fsm.env
    roots = state["root_states"]
    points = held_points(state, runtime.points)
    aperture = -state["dof_pos"][:, env.gripper_joint_ids[0]]
    geometry = runtime.scene(coordinator, state)
    destination = runtime.external.clone()
    surface = runtime.external_z.clone()
    if runtime.to_basket:
        center = (runtime.basket.floor_lower[:2] + runtime.basket.floor_upper[:2]) / 2
        height, _ = runtime.basket.support(center[None])
        local = roots.new_zeros(fsm.num_envs, 3)
        local[:, :2] = center
        local[:, 2] = torch.maximum(height, height.new_tensor(runtime.basket.rim_z))
        destination = _quat_rotate(roots[:, 3:7], local) + roots[:, :3]
        surface = destination[:, 2]
    top = torch.ones_like(runtime.external_top) if runtime.to_basket else runtime.external_top
    profile = placement_profile(
        runtime.points,
        runtime.point_mask,
        destination,
        state["object_state"][:, 3:7],
        fsm.command_compensation.ground_z,
    )
    # Placement does not require the object's footprint axes to align to jaws.
    profile["direction_sensitive"] = torch.zeros_like(top)
    orientation, _ = grasp_orientation(state, profile, top)
    runtime.place_goal[rows] = destination[rows]
    capacity = fsm.arm_path.capacity
    positions = state["ee_pos"][rows, None].expand(-1, capacity, -1).clone()
    orientations = state["ee_orn"][rows, None].expand(-1, capacity, -1).clone()
    lengths = torch.ones(len(rows), device=fsm.device, dtype=torch.long)
    valid = torch.zeros(len(rows), device=fsm.device, dtype=torch.bool)
    selections = torch.full_like(lengths, -1)
    offsets = roots.new_tensor(
        [
            [0, 0],
            [-0.03, 0],
            [0.03, 0],
            [0, -0.03],
            [0, 0.03],
            [-0.03, -0.03],
            [-0.03, 0.03],
            [0.03, -0.03],
            [0.03, 0.03],
        ]
    )
    for choices in (offsets[:1], offsets[1:]):
        pending = torch.where(~valid)[0]
        if not len(pending):
            break
        owners = rows[pending].repeat_interleave(len(choices))
        q = orientation[owners]
        held = points[owners]
        local = {
            key: state[key][owners] for key in ("root_states", "ee_pos", "ee_orn", "object_state")
        }
        end, world = release_pose(
            local,
            held,
            runtime.point_mask[owners],
            destination[owners],
            surface[owners],
            q,
            coordinator.controllers[0].collision,
            choices.repeat(len(pending), 1),
        )
        local["arm_joint_positions"] = state["dof_pos"][owners][:, env.arm_joint_ids]
        scene = CarriedScene(
            geometry.select(owners), held, runtime.point_mask[owners], aperture[owners]
        )
        collision = CarriedCollision(
            coordinator.controllers[0].collision, held, runtime.point_mask[owners], aperture[owners]
        )
        nodes, node_q, node_lengths, connected, _ = plan_pregrasp_path(
            local,
            end,
            q,
            coordinator.controllers[0].limits,
            collision,
            scene,
        )
        path, timed = retime_grasp_approach_batch(
            nodes, node_q, end, float(env.dt), capacity=capacity
        )
        reachable, _ = validate_pick_pose_path(
            *path,
            local["root_states"],
            local["arm_joint_positions"],
            coordinator.controllers[0].limits,
            feedback_ground_z=fsm.command_compensation.ground_z[owners],
            descent_target_z=end[:, 2],
            start_residual_fade_m=0.05,
        )
        # Opening must also be safe at the release pose; holding and opening use
        # different jaw envelopes, exactly as in the grasp approach planners.
        open_gap = coordinator.controllers[0].collision.gripper_clearance(
            geometry.select(owners),
            end[:, None],
            q[:, None],
            maximum_distance_m=GRASP_CLEARANCE_M + 0.0001,
        )[:, 0]
        okay = connected & timed & reachable & (open_gap >= GRASP_CLEARANCE_M)
        if runtime.to_basket:
            inverse_root = roots[owners, 3:7].clone()
            inverse_root[:, 1:] *= -1
            corners = _quat_rotate(
                inverse_root[:, None], end[:, None] + world - roots[owners, None, :3]
            )
            lo = (
                corners[..., :2]
                .masked_fill(~runtime.point_mask[owners, :, None], torch.inf)
                .amin(1)
            )
            hi = (
                corners[..., :2]
                .masked_fill(~runtime.point_mask[owners, :, None], -torch.inf)
                .amax(1)
            )
            okay &= (
                (lo >= runtime.basket.floor_lower[:2] + 0.006)
                & (hi <= runtime.basket.floor_upper[:2] - 0.006)
            ).all(-1)
        available = okay.reshape(len(pending), len(choices))
        found = available.any(-1)
        best = available.long().argmax(-1)
        local_index = (
            torch.arange(len(pending), device=fsm.device)[found] * len(choices) + best[found]
        )
        accepted = pending[found]
        positions[accepted], orientations[accepted], lengths[accepted] = (
            v[local_index] for v in path
        )
        valid[accepted] = True
        selections[accepted] = best[found] + (0 if len(choices) == 1 else 1)
    selected_tilt = positions.new_zeros(len(rows))
    pending = torch.where(~valid)[0]
    if len(pending):
        from gr00t.rl.pick.place_routes import plan_tilted_release

        relaxed, found, tilt_report = plan_tilted_release(
            runtime,
            coordinator,
            state,
            rows[pending],
            orientation[rows[pending]],
            destination[rows[pending]],
            surface[rows[pending]],
        )
        accepted = pending[found]
        positions[accepted], orientations[accepted], lengths[accepted] = (v[found] for v in relaxed)
        valid[accepted] = True
        selections[accepted] = 9
        selected_tilt[pending] = tilt_report["placement_tilt_deg"]
    return (
        (positions, orientations, lengths),
        valid,
        {
            "selected_release_candidate": selections,
            "placement_top_down": top[rows],
            "destination_position_world_m": destination[rows],
            "destination_support_height_world_m": surface[rows],
            "placement_tilt_deg": selected_tilt,
        },
    )
