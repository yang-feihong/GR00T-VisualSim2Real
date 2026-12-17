"""Angle-only release search, with one batch of complete candidate routes."""

import torch

from gr00t.rl.robot_control.precision import planning_precision
from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.pose_planning import PLANNING_POSITION_TOLERANCE_M, solve_pose_grid
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
from gr00t.rl.pick.planning import retime_grasp_approach_batch
from gr00t.rl.robot_control.motion_planning import plan_ee_path
from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path
from gr00t.rl.pick.task_config import MIDDLE_PRESET
from gr00t.rl.pick.placement_footprint import placement_footprint_inside


@planning_precision
def release_angle_bank(orientation, top_down):
    """125 world-frame rotations, with columns (heading, transverse, horizontal).

    Heading rotates about world Z. The reference horizontal axis is the
    gripper X projection for side placement, or gripper Z projection for top
    placement (gripper X points down). The other horizontal axis is Z cross
    that axis. Compose Rz(heading) Rtransverse(beta) Raxis(gamma) Rreference.
    Thus headings alone preserve vertical/horizontal gripper approach.
    """
    heading = orientation.new_tensor([0, 45, -45, 90, -90])
    tilt = orientation.new_tensor([0, 10, -10, 20, -20])
    angles = torch.cartesian_prod(heading, tilt, tilt)
    reference_axis = orientation.new_zeros(len(orientation), 3)
    reference_axis[:, 0] = (~top_down).to(orientation.dtype)
    reference_axis[:, 2] = top_down.to(orientation.dtype)
    axis = _quat_rotate(orientation, reference_axis)
    axis = torch.cat((axis[:, :2], torch.zeros_like(axis[:, :1])), -1)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    vertical = torch.zeros_like(axis)
    vertical[:, 2] = 1
    transverse = torch.cross(vertical, axis, dim=-1)
    half = angles * (torch.pi / 360)

    def rotation(direction, column):
        return torch.cat((half[None, :, column:column+1].cos().expand(len(orientation), -1, -1),
                          direction[:, None] * half[None, :, column:column+1].sin()), -1)

    yaw = rotation(vertical, 0)
    pitch = rotation(transverse, 1)
    roll = rotation(axis, 2)
    candidate = _quat_multiply(yaw, _quat_multiply(pitch, _quat_multiply(roll, orientation[:, None])))
    return candidate, angles


@planning_precision
def plan_release_search(runtime, coordinator, state, rows, orientation, destination, surface, base_end, top_down):
    """All angles share exactly one EE position; select among fully valid paths.

    Endpoint IK/clearance/footprint checks use the environment x angle grid.
    All surviving complete paths are planned and validated together, then the
    minimum squared joint distance to middle preset wins (bank order breaks ties).
    """
    from gr00t.rl.pick.transfer import CarriedCollision, CarriedScene, held_points
    from gr00t.rl.robot_control.ee_planning import sampled_ee_contact_clear

    fsm, env = runtime.fsm, runtime.fsm.env
    model, limits = coordinator.controllers[0].collision, coordinator.controllers[0].limits
    count, capacity = len(rows), fsm.arm_path.capacity
    geometry = runtime.scene(coordinator, state)
    held = held_points(state, runtime.points)
    aperture = -state["dof_pos"][:, env.gripper_joint_ids[0]]
    ground = fsm.command_compensation.ground_z
    quaternions, angles = release_angle_bank(orientation[rows], top_down)
    choices = len(angles)
    endpoints = base_end[:, None].expand(-1, choices, -1)
    world = endpoints[..., None, :] + _quat_rotate(quaternions[:, :, None], held[rows, None])
    footprint = placement_footprint_inside(runtime, geometry, state, rows, world, destination[rows], surface[rows])
    solution = solve_pose_grid(endpoints, quaternions, state["root_states"][rows],
                              state["dof_pos"][rows][:, env.arm_joint_ids], limits,
                              query_mask=footprint)
    feasible = torch.zeros_like(footprint)
    cost = base_end.new_full((count, choices), torch.inf)
    if solution is not None:
        margin = torch.minimum(solution.arm_joint_positions - limits[:, 0],
                               limits[:, 1] - solution.arm_joint_positions).amin(-1)
        feasible = footprint & (solution.position_error.norm(dim=-1) <= PLANNING_POSITION_TOLERANCE_M)
        feasible &= (solution.orientation_error.norm(dim=-1) <= 1e-4) & (margin >= 0)
        scene = CarriedScene(geometry.select(rows), held[rows], runtime.point_mask[rows], aperture[rows])
        collision = CarriedCollision(model, held[rows], runtime.point_mask[rows], aperture[rows])
        options = dict(query_mask=feasible, maximum_distance_m=GRASP_CLEARANCE_M + 0.0001)
        closed_gap = collision.gripper_clearance(scene, endpoints, quaternions, **options)
        open_gap = model.gripper_clearance(geometry.select(rows), endpoints, quaternions, **options)
        feasible &= (closed_gap >= GRASP_CLEARANCE_M) & (open_gap >= GRASP_CLEARANCE_M)
        cost = (solution.arm_joint_positions - base_end.new_tensor(MIDDLE_PRESET)).square().sum(-1)

    p_out = state["ee_pos"][rows, None].expand(-1, capacity, -1).clone()
    q_out = state["ee_orn"][rows, None].expand(-1, capacity, -1).clone()
    lengths = torch.ones(count, device=base_end.device, dtype=torch.long)
    selected = torch.full_like(lengths, -1)
    path_valid = torch.zeros_like(feasible)
    parents, candidate = torch.where(feasible)
    if len(parents):
        owner = rows[parents]
        end, q = endpoints[parents, candidate], quaternions[parents, candidate]
        local = {key: state[key][owner] for key in ("root_states", "ee_pos", "ee_orn", "object_state")}
        from gr00t.rl.robot_control.ee_commands import ee_contact_origin
        local.update(ee_contact_origin(state,owner))
        local["ee_pos"], local["ee_orn"] = fsm.ee_path_start(state, owner)
        local["arm_joint_positions"] = state["dof_pos"][owner][:, env.arm_joint_ids]
        carried_scene = CarriedScene(geometry.select(owner), held[owner], runtime.point_mask[owner], aperture[owner])
        carried = CarriedCollision(model, held[owner], runtime.point_mask[owner], aperture[owner])
        nodes, node_q, _, connected = plan_ee_path(local, end, q, limits, carried, carried_scene, dt=float(env.dt))
        path, timed = retime_grasp_approach_batch(nodes, node_q, end, float(env.dt), capacity=capacity)
        connected &= sampled_ee_contact_clear(carried, carried_scene, *path, float(env.dt),initial_state=local)
        reachable, _ = validate_pick_pose_path(*path, local["root_states"], local["arm_joint_positions"], limits,
            feedback_ground_z=ground[owner], descent_target_z=end[:, 2], start_residual_fade_m=0.05)
        path_valid[parents, candidate] = connected & timed & reachable
        scores = cost.masked_fill(~path_valid, torch.inf)
        best = scores.argmin(-1)
        valid = path_valid.any(-1)
        # Invert the compact path batch without a loop over candidates or rows.
        lookup = torch.full_like(feasible, -1, dtype=torch.long)
        lookup[parents, candidate] = torch.arange(len(parents), device=base_end.device)
        accepted = torch.where(valid)[0]
        source = lookup[accepted, best[accepted]]
        p_out[accepted], q_out[accepted], lengths[accepted] = (v[source] for v in path)
        selected[accepted] = best[accepted]
    valid = path_valid.any(-1)
    return (p_out, q_out, lengths), valid, {
        "selected_release_candidate": selected,
        "placement_angles_deg": torch.where(valid[:, None], angles[selected.clamp_min(0)], -999),
        "release_position_world_m": base_end,
        "release_height_above_ground_m": base_end[:, 2] - ground[rows],
        "release_endpoint_candidates": torch.full_like(lengths, choices),
        "release_footprint_valid_count": footprint.sum(-1),
        "release_feasible_endpoint_count": feasible.sum(-1),
        "release_valid_path_count": path_valid.sum(-1),
        "release_middle_joint_cost": torch.where(valid, cost.masked_fill(~path_valid, torch.inf).amin(-1), -1),
    }
