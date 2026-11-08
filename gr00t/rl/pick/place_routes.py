"""Relax placement alignment with the shared tilt bank and pregrasp roadmap."""

import torch

from gr00t.rl.auto_open.motion_math import _quat_multiply
from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.auto_open.pose_planning import PLANNING_POSITION_TOLERANCE_M, solve_pose_grid
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
from gr00t.rl.pick.grasp_rules import wrist_tilt_bank
from gr00t.rl.pick.planning import retime_grasp_approach_batch
from gr00t.rl.pick.pregrasp_path import plan_pregrasp_path
from gr00t.rl.pick.transfer import CarriedCollision, CarriedScene, held_points, release_pose
from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path


def plan_tilted_release(runtime, coordinator, state, rows, orientation, destination, surface):
    """Pool endpoint alternatives; fully validate at most four best routes.

    The prescribed destination is unchanged. Small wrist tilts are legal for
    placing and do not relax any inverse, collision or physical support test.
    """
    fsm, env = runtime.fsm, runtime.fsm.env
    model, limits = coordinator.controllers[0].collision, coordinator.controllers[0].limits
    count, capacity = len(rows), fsm.arm_path.capacity
    delta, angles = wrist_tilt_bank(state["ee_pos"])
    delta, angles = delta[1:], angles[1:]
    choices = len(delta)
    owners = rows.repeat_interleave(choices)
    candidate_q = _quat_multiply(orientation[:, None], delta[None])
    held = held_points(state, runtime.points)
    aperture = -state["dof_pos"][:, env.gripper_joint_ids[0]]
    local = {key: state[key][owners] for key in ("root_states", "ee_pos", "ee_orn", "object_state")}
    endpoints, world = release_pose(
        local,
        held[owners],
        runtime.point_mask[owners],
        destination.repeat_interleave(choices, 0),
        surface.repeat_interleave(choices),
        candidate_q.flatten(0, 1),
        model,
    )
    endpoints = endpoints.reshape(count, choices, 3)
    solution = solve_pose_grid(
        endpoints.double(),
        candidate_q.double(),
        state["root_states"][rows].double(),
        state["dof_pos"][rows][:, env.arm_joint_ids].double(),
        limits.double(),
    )
    margin = torch.minimum(
        solution.arm_joint_positions - limits[:, 0], limits[:, 1] - solution.arm_joint_positions
    ).amin(-1)
    feasible = (
        (solution.position_error.norm(dim=-1) <= PLANNING_POSITION_TOLERANCE_M)
        & (solution.orientation_error.norm(dim=-1) <= 1e-4)
        & (margin >= 0)
    )
    geometry = runtime.scene(coordinator, state)
    carried_scene = CarriedScene(
        geometry.select(rows), held[rows], runtime.point_mask[rows], aperture[rows]
    )
    carried = CarriedCollision(model, held[rows], runtime.point_mask[rows], aperture[rows])
    options = dict(query_mask=feasible, maximum_distance_m=GRASP_CLEARANCE_M + 0.0001)
    closed_gap = carried.gripper_clearance(carried_scene, endpoints, candidate_q, **options)
    open_gap = model.gripper_clearance(geometry.select(rows), endpoints, candidate_q, **options)
    feasible &= (closed_gap >= GRASP_CLEARANCE_M) & (open_gap >= GRASP_CLEARANCE_M)
    if runtime.to_basket:
        inverse = state["root_states"][owners, 3:7].clone()
        inverse[:, 1:] *= -1
        corners = _quat_rotate(
            inverse[:, None],
            endpoints.flatten(0, 1)[:, None] + world - state["root_states"][owners, None, :3],
        )
        lo = corners[..., :2].masked_fill(~runtime.point_mask[owners, :, None], torch.inf).amin(1)
        hi = corners[..., :2].masked_fill(~runtime.point_mask[owners, :, None], -torch.inf).amax(1)
        fits = (
            (lo >= runtime.basket.floor_lower[:2] + 0.006)
            & (hi <= runtime.basket.floor_upper[:2] - 0.006)
        ).all(-1)
        feasible &= fits.reshape(count, choices)
    cost = angles[None] + (0.035 - margin).clamp_min(0)
    cost = cost.masked_fill(~feasible, torch.inf)
    best = cost.argsort(dim=-1, stable=True)[:, :4]
    parents = torch.where(feasible.any(-1))[0]
    p_out = state["ee_pos"][rows, None].expand(-1, capacity, -1).clone()
    q_out = state["ee_orn"][rows, None].expand(-1, capacity, -1).clone()
    lengths = torch.ones(count, device=fsm.device, dtype=torch.long)
    valid = torch.zeros(count, device=fsm.device, dtype=torch.bool)
    selected_angle = angles.new_full((count,), -1)
    if len(parents):
        selected = parents.repeat_interleave(4) * choices + best[parents].flatten()
        owner = rows[parents].repeat_interleave(4)
        end, q = endpoints.flatten(0, 1)[selected], candidate_q.flatten(0, 1)[selected]
        local = {
            key: state[key][owner] for key in ("root_states", "ee_pos", "ee_orn", "object_state")
        }
        local["arm_joint_positions"] = state["dof_pos"][owner][:, env.arm_joint_ids]
        scene = CarriedScene(
            geometry.select(owner), held[owner], runtime.point_mask[owner], aperture[owner]
        )
        collision = CarriedCollision(model, held[owner], runtime.point_mask[owner], aperture[owner])
        nodes, node_q, _, connected, _ = plan_pregrasp_path(
            local,
            end,
            q,
            limits,
            collision,
            scene,
            require_reachability=True,
        )
        path, timed = retime_grasp_approach_batch(
            nodes, node_q, end, float(env.dt), capacity=capacity
        )
        reachable, _ = validate_pick_pose_path(
            *path,
            local["root_states"],
            local["arm_joint_positions"],
            limits,
            start_residual_fade_m=0.05,
        )
        passed = (connected & timed & reachable & feasible.flatten()[selected]).reshape(-1, 4)
        found = passed.any(-1)
        first = passed.long().argmax(-1)
        chosen = torch.arange(len(parents), device=fsm.device)[found] * 4 + first[found]
        accepted = parents[found]
        p_out[accepted], q_out[accepted], lengths[accepted] = (v[chosen] for v in path)
        valid[accepted] = True
        selected_angle[accepted] = angles[best[parents[found], first[found]]]
    return (
        (p_out, q_out, lengths),
        valid,
        {
            "placement_tilt_deg": selected_angle,
            "tilt_endpoint_feasible_count": feasible.sum(-1),
        },
    )
