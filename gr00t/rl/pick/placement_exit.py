"""Open-jaw withdrawal and optional base clearance before arm reset, all batched."""

import torch
from gr00t.rl.robot_control.precision import planning_precision

from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
from gr00t.rl.scene.batched_geometry import BatchedCompositeGeometry
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M, path_clearance_with_escape
from gr00t.rl.pick.planning import retime_grasp_approach_batch
from gr00t.rl.pick.scene_object_geometry import bind_rigid_frames
from gr00t.rl.pick.task_config import MIDDLE_PRESET
from gr00t.rl.pick.transfer import plan_preset_batch
from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path


def reset_scene(runtime, coordinator, state, owners, roots, *, body_only=False):
    """Predict translating basket/payload frames; room and placed exterior target stay put."""
    factory = coordinator.external_geometry if runtime.to_basket or coordinator.basket_geometry is None else coordinator.basket_geometry
    factory.update(state)
    _, target = factory.with_target(state)
    shift = roots[:, :3] - state["root_states"][owners, :3]
    parts = [factory.rooms.select(owners)]
    for prop in factory.props:
        view = prop.select(owners)
        if not runtime.to_basket and coordinator.basket_geometry is not None:
            if body_only:
                continue
            bind_rigid_frames(view, view.origins + shift, view.orientations)
        parts.append(view)
    view = target.select(owners)
    if runtime.to_basket:
        if not body_only:
            bind_rigid_frames(view, view.origins + shift, view.orientations)
            parts.append(view)
    else:
        parts.append(view)
    if not body_only:
        basket = runtime.basket_view.select(owners)
        bind_rigid_frames(basket, roots[:, :3], roots[:, 3:7])
        parts.append(basket)
    return BatchedCompositeGeometry(tuple(parts))


@planning_precision
def check_withdrawal_paths(runtime, coordinator, state, owners, end, orientation):
    """Same closed-loop path/clearance contracts for straight and turning retreats."""
    fsm, model = runtime.fsm, coordinator.controllers[0].collision
    capacity = fsm.arm_path.capacity
    geometry = runtime.scene(coordinator, state).select(owners)
    factory = coordinator.external_geometry if runtime.to_basket or coordinator.basket_geometry is None else coordinator.basket_geometry
    _, target = factory.with_target(state)
    target = target.select(owners)
    local = {k: state[k][owners] for k in ("root_states", "ee_pos", "ee_orn")}
    local["arm_joint_positions"] = state["dof_pos"][owners][:, fsm.env.arm_joint_ids]
    aperture = -state["dof_pos"][owners, fsm.env.gripper_joint_ids[0]]
    nodes = torch.stack((local["ee_pos"], end), 1)
    node_q = torch.stack((local["ee_orn"], orientation), 1)
    path, timed = retime_grasp_approach_batch(
        nodes, node_q, end, float(fsm.env.dt), capacity=capacity)
    positions, orientations, lengths = path
    active = torch.arange(positions.shape[1], device=fsm.device)[None] < lengths[:, None]
    gap = model.gripper_pose_clearance(
        geometry,
        positions,
        orientations,
        aperture[:, None].expand_as(active),
        maximum_distance_m=GRASP_CLEARANCE_M + 0.0001,
        query_mask=active,
    )
    clear = path_clearance_with_escape(gap, positions, active, dt=float(fsm.env.dt))
    fixed, moving = model._gripper_local_surfaces(end)
    delta = torch.pi / 3 - aperture
    rotation = torch.stack(((delta / 2).cos(), delta * 0, (delta / 2).sin(), delta * 0), -1)
    target_gap = torch.minimum(
        target.rigid_surface_clearance(
            positions, orientations, fixed, signed_distance=True, check_rays=False, query_mask=active
        ),
        target.rigid_surface_clearance(
            positions,
            _quat_multiply(orientations, rotation[:, None]),
            moving,
            signed_distance=True,
            check_rays=False,
            query_mask=active,
        ),
    )
    # Target and environment keep independent contact histories.
    target_clear = path_clearance_with_escape(
        target_gap, positions, active, dt=float(fsm.env.dt),
    )
    connected = clear & target_clear
    reachable, reach_report = validate_pick_pose_path(
        *path,
        local["root_states"],
        local["arm_joint_positions"],
        coordinator.controllers[0].limits,
        start_residual_fade_m=0.05,
    )
    clearance = model.gripper_closing_clearance(
        BatchedCompositeGeometry((geometry, target)),
        end[:, None],
        orientation[:, None],
        end.new_zeros(len(end), 1),
        maximum_distance_m=GRASP_CLEARANCE_M + 0.0001,
    )[:, 0]
    valid = connected & timed & reachable & (clearance >= GRASP_CLEARANCE_M)
    return (
        path,
        valid,
        {
            "closing_clearance_m": clearance,
            "path_connected": connected,
            "path_reachable": reachable,
            "initial_target_gap": target_gap[:, 0],
            "maximum_position_error_m": reach_report["max_position_error_m"],
            "maximum_orientation_error_rad": reach_report["max_orientation_error"],
        },
    )


@planning_precision
def plan_withdrawal(runtime, coordinator, state, rows):
    """Withdraw after side placement, pooling small wrist turns when needed."""
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid
    from gr00t.rl.pick.grasp_rules import wrist_tilt_bank

    fsm, model = runtime.fsm, coordinator.controllers[0].collision
    runtime.exit_coordinator = coordinator
    count, capacity = len(rows), fsm.arm_path.capacity
    p = state["ee_pos"][rows, None].expand(-1, capacity, -1).clone()
    q = state["ee_orn"][rows, None].expand(-1, capacity, -1).clone()
    lengths = torch.ones(count, device=fsm.device, dtype=torch.long)
    direction = state["ee_pos"][rows, :2] - runtime.external[rows, :2]
    fallback = state["root_states"][rows, :2] - runtime.external[rows, :2]
    direction = torch.where((direction.norm(dim=-1) > 0.02)[:, None], direction, fallback)
    direction /= direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    distances = p.new_tensor([0.02, 0.03, 0.06])
    owners = rows.repeat_interleave(len(distances))
    end = state["ee_pos"][owners].clone()
    end[:, :2] += (direction[:, None] * distances[None, :, None]).flatten(0, 1)
    orientation = state["ee_orn"][owners]
    path, okay, diagnostics = check_withdrawal_paths(
        runtime, coordinator, state, owners, end, orientation
    )
    available = okay.reshape(count, len(distances))
    valid = available.any(-1)
    best = available.long().argmax(-1)
    from gr00t.rl.data_collection.planning import record_search
    record_search(rows=rows, parameters={"position_world_m": end.reshape(count, len(distances), 3),
                  "orientation_world_wxyz": orientation.reshape(count, len(distances), 4)},
                  checks={"path_feasible": available}, selected_index=torch.where(valid, best, -1),
                  policy="first_feasible_short_withdrawal")
    chosen = torch.arange(count, device=fsm.device) * len(distances) + best
    p[valid], q[valid], lengths[valid] = (v[chosen[valid]] for v in path)
    report = {key: value[chosen].clone() for key, value in diagnostics.items()}
    report["withdrawal_distance_m"] = distances[best].clone()
    report["withdrawal_tilt_deg"] = p.new_zeros(count)
    pending = torch.where(~valid)[0]
    if len(pending):
        delta, angles = wrist_tilt_bank(p)
        delta, angles = delta[1:], angles[1:]
        choices = len(distances) * len(delta)
        owner = rows[pending].repeat_interleave(choices)
        target = state["ee_pos"][owner].clone()
        ds = distances.repeat_interleave(len(delta))
        target[:, :2] += (direction[pending, None] * ds[None, :, None]).flatten(0, 1)
        rotation = _quat_multiply(
            state["ee_orn"][rows[pending], None], delta.repeat(len(distances), 1)[None]
        )
        rotation = rotation.reshape(len(pending), choices, 4)
        positions = target.reshape(len(pending), choices, 3)
        limits = coordinator.controllers[0].limits
        inverse = solve_pose_grid(
            positions.double(),
            rotation.double(),
            state["root_states"][rows[pending]].double(),
            state["dof_pos"][rows[pending]][:, fsm.env.arm_joint_ids].double(),
            limits.double(),
        )
        margin = torch.minimum(
            inverse.arm_joint_positions - limits[:, 0], limits[:, 1] - inverse.arm_joint_positions
        ).amin(-1)
        feasible = (
            (inverse.position_error.norm(dim=-1) <= 0.004)
            & (inverse.orientation_error.norm(dim=-1) <= 1e-4)
            & (margin >= 0)
        )
        geometry = runtime.scene(coordinator, state, include_target=True).select(rows[pending])
        gap = model.gripper_closing_clearance(
            geometry,
            positions,
            rotation,
            positions.new_zeros(len(pending), choices),
            query_mask=feasible,
            maximum_distance_m=GRASP_CLEARANCE_M + 0.0001,
        )
        inverse_feasible = feasible.clone()
        feasible &= gap >= GRASP_CLEARANCE_M
        record_search(rows=rows[pending], parameters={"position_world_m": positions,
                      "orientation_world_wxyz": rotation}, checks={"inverse_feasible": inverse_feasible,
                      "clear": gap >= GRASP_CLEARANCE_M}, evaluated={"clear": inverse_feasible},
                      scores={"clearance_m": gap}, selected_index=torch.full_like(pending, -1),
                      policy="screen_withdrawal_endpoints_before_top_eight_path_checks")
        cost = angles.repeat(len(distances))[None] + ds[None]
        order = (
            cost.expand(len(pending), -1)
            .masked_fill(~feasible, torch.inf)
            .argsort(dim=-1, stable=True)[:, :8]
        )
        active = torch.where(feasible.any(-1))[0]
        if len(active):
            selected = active.repeat_interleave(8) * choices + order[active].flatten()
            source = rows[pending[active]].repeat_interleave(8)
            paths, passed, detail = check_withdrawal_paths(
                runtime,
                coordinator,
                state,
                source,
                target[selected],
                rotation.flatten(0, 1)[selected],
            )
            passed &= feasible.flatten()[selected]
            passed = passed.reshape(len(active), 8)
            found = passed.any(-1)
            first = passed.long().argmax(-1)
            record_search(rows=rows[pending[active]], parameters={
                          "position_world_m": target[selected].reshape(len(active), 8, 3)},
                          candidate_ids=order[active], checks={"path_feasible": passed},
                          selected_index=torch.where(found, first, -1),
                          policy="first_feasible_of_eight_ranked_withdrawal_paths")
            chosen = torch.arange(len(active), device=fsm.device)[found] * 8 + first[found]
            accepted = pending[active[found]]
            p[accepted], q[accepted], lengths[accepted] = (value[chosen] for value in paths)
            valid[accepted] = True
            for key, value in detail.items():
                report[key][accepted] = value[chosen]
            bank = order[active[found], first[found]]
            report["withdrawal_distance_m"][accepted] = ds[bank]
            report["withdrawal_tilt_deg"][accepted] = angles.repeat(len(distances))[bank]
    return (p, q, lengths), valid, report


def reset_routes(runtime, coordinator, state, owners, roots):
    """Reuse the existing preset planner at hypothetical measured base stations."""
    fsm, model = runtime.fsm, coordinator.controllers[0].collision
    local = {k: state[k][owners] for k in ("ee_pos", "ee_orn", "object_state")}
    local["root_states"] = roots
    local["arm_joint_positions"] = state["dof_pos"][owners][:, fsm.env.arm_joint_ids]
    return plan_preset_batch(
        local,
        roots.new_tensor(MIDDLE_PRESET).expand(len(owners), -1),
        coordinator.controllers[0].limits,
        model,
        None,  # The deployed preset algorithm does not query room geometry.
        float(fsm.env.dt),
        points=runtime.points[owners],
        mask=runtime.point_mask[owners],
        aperture=roots.new_zeros(len(owners)),
        carrying=False,
        capacity=fsm.arm_path.capacity,
        physical_limits=runtime.physical_limits,
    )


def base_retreat_clear(runtime, coordinator, state, owners, roots):
    """Check body, arm and closed jaws along the entire retreat, with moving basket frames."""
    fsm, model = runtime.fsm, coordinator.controllers[0].collision
    phase = torch.linspace(0, 1, 33, device=fsm.device)
    start = state["root_states"][owners]
    path = start[:, None] + phase[None, :, None] * (roots - start)[:, None]
    owner = owners.repeat_interleave(len(phase))
    flat = path.flatten(0, 1)
    scene = reset_scene(runtime, coordinator, state, owner, flat)
    joints = state["dof_pos"][owner][:, fsm.env.arm_joint_ids]
    gap = model.clearance(
        scene,
        flat[:, None],
        joints[:, None],
        include_gripper=False,
        maximum_distance_m=GRASP_CLEARANCE_M + 0.0001,
    )[:, 0]
    pos, rotation, _ = b2z1_gripper_pose_and_jacobian(flat[:, :3], flat[:, [4, 5, 6, 3]], joints)
    from legged_gym.utils.ee_steady_inverse_gpu import _matrix_to_quaternion_wxyz

    orn = _matrix_to_quaternion_wxyz(rotation)
    gap = torch.minimum(
        gap,
        model.gripper_pose_clearance(
            scene,
            pos[:, None],
            orn[:, None],
            pos.new_zeros(len(pos), 1),
            maximum_distance_m=GRASP_CLEARANCE_M + 0.0001,
        )[:, 0],
    )
    body_scene = reset_scene(runtime, coordinator, state, owner, flat, body_only=True)
    body_gap = body_scene.rigid_surface_clearance(
        flat[:, None, :3],
        flat[:, None, 3:7],
        model.base_outline_points,
        check_rays=False,
        maximum_distance_m=GRASP_CLEARANCE_M + 0.0001,
    )[:, 0]
    gap = torch.minimum(gap, body_gap).reshape(len(owners), len(phase))
    # Same straight segment timing as the installed BasePoseTrajectory.
    from gr00t.rl.robot_control.base_trajectory import BaseTrajectoryConfig, wrapped_angle
    from gr00t.rl.robot_control.motion_math import _yaw_from_wxyz
    config = getattr(fsm.base_path, 'config', BaseTrajectoryConfig())
    duration = torch.maximum((roots[:, :2]-start[:, :2]).norm(dim=-1)/config.linear_speed_m_s,
        wrapped_angle(_yaw_from_wxyz(roots[:, 3:7])-_yaw_from_wxyz(start[:, 3:7])).abs()/config.angular_speed_rad_s)
    duration = (duration/float(fsm.env.dt)).ceil()*float(fsm.env.dt)
    return path_clearance_with_escape(gap, path[..., :3], torch.ones_like(gap, dtype=torch.bool),
                                      dt=float(fsm.env.dt), sample_times_s=duration[:, None]*phase[None])


def install_reset_clearance(runtime, coordinator, state, rows):
    """Stay if reset is clear; otherwise choose the shortest checked retreat."""
    from gr00t.rl.pick.task_config import RESET_ARRIVAL

    fsm = runtime.fsm
    roots = state["root_states"][rows]
    _, _, valid, report = reset_routes(runtime, coordinator, state, rows, roots)
    distance = roots.new_zeros(len(rows))
    goal = roots.clone()
    pending = torch.where(~valid)[0]
    if len(pending):
        distances = roots.new_tensor([0.10, 0.20, 0.30, 0.40])
        owner = rows[pending].repeat_interleave(len(distances))
        candidate = state["root_states"][owner].clone()
        # Retreat along the body's rearward heading, with no yaw change.
        backward = _quat_rotate(candidate[:, 3:7], candidate.new_tensor([-1.0, 0, 0]))
        backward[:, 2] = 0
        backward /= backward.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        candidate[:, :3] += backward * distances.repeat(len(pending))[:, None]
        _, _, reachable, _ = reset_routes(runtime, coordinator, state, owner, candidate)
        reachable &= base_retreat_clear(runtime, coordinator, state, owner, candidate)
        feasible = reachable.reshape(len(pending), len(distances))
        found = feasible.any(-1)
        first = feasible.long().argmax(-1)
        from gr00t.rl.data_collection.planning import record_search
        record_search(rows=rows[pending], parameters={"root_state_world": candidate.reshape(len(pending), len(distances), -1)},
                      checks={"feasible": feasible}, selected_index=torch.where(found, first, -1),
                      policy="shortest_checked_reset_retreat")
        accepted = pending[found]
        selected = (
            torch.arange(len(pending), device=fsm.device)[found] * len(distances) + first[found]
        )
        goal[accepted] = candidate[selected]
        distance[accepted] = distances[first[found]]
        valid[accepted] = True
    fsm.fail(rows[~valid], 21)
    accepted = rows[valid]
    roots, goal = roots[valid], goal[valid]
    w, x, y, z = roots[:, 3:7].unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    start = torch.cat((roots[:, :2], yaw[:, None]), -1)
    target = torch.cat((goal[:, :2], yaw[:, None]), -1)
    fsm.base_path.install(accepted, start, target[:, None], float(fsm.env.dt))
    fsm.hold_xy[accepted], fsm.hold_yaw[accepted] = target[:, :2], yaw
    runtime.reset_joints[accepted] = state["dof_pos"][accepted][:, fsm.env.arm_joint_ids].to(runtime.reset_joints)
    fsm.reset_base_arrival(accepted, RESET_ARRIVAL)
    coordinator.carry_diagnostics.append(
        (
            rows.clone(),
            "reset_clearance",
            valid,
            {
                "retreat_distance_m": distance,
                "initial_reset_reachable": report["candidate_feasible"].any(-1),
            },
        )
    )
