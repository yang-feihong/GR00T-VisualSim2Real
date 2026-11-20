"""Bounded release-pose search; endpoint pruning precedes complete route checks."""

import torch

from gr00t.rl.robot_control.precision import planning_precision

from gr00t.rl.robot_control.motion_math import _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.pose_planning import PLANNING_POSITION_TOLERANCE_M, solve_pose_grid
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
from gr00t.rl.pick.planning import retime_grasp_approach_batch
from gr00t.rl.robot_control.motion_planning import plan_ee_path
from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path

HEIGHT_CANDIDATES = 3
FALLBACK_ROUTE_LIMIT = 3


def release_height_bank(minimum, current):
    """The geometric/30cm floor is a lower bound, not a prescribed endpoint."""
    upper = torch.maximum(minimum, current)
    heights = torch.stack((minimum, (minimum + upper) / 2, upper), -1)
    distinct = torch.ones_like(heights, dtype=torch.bool)
    distinct[:, 1:] = heights[:, 1:] - heights[:, :-1] > 1e-5
    return heights, distinct


def fallback_wrist_bank(reference):
    """Four uniform tilt directions at 5/10/15/20 degrees, no asset rules."""
    angles = reference.new_tensor([5, 10, 15, 20]).repeat_interleave(4)
    azimuth = torch.arange(4, device=reference.device, dtype=reference.dtype).repeat(4) * (torch.pi / 2)
    half = angles * (torch.pi / 360)
    delta = torch.stack(
        (half.cos(), half * 0, half.sin() * azimuth.cos(), half.sin() * azimuth.sin()), -1
    )
    return delta, angles


@planning_precision
def plan_release_search(
    runtime, coordinator, state, rows, orientation, destination, surface, base_end, base_world
):
    """Three central heights first; only failed rows use 24 local alternatives.

    At most six complete routes per request. Endpoint IK, held/open clearance,
    and basket fit prune candidates before any roadmap work. No execution or
    acceptance condition is changed here.
    """
    from gr00t.rl.pick.transfer import CarriedCollision, CarriedScene, held_points, release_pose

    fsm, env = runtime.fsm, runtime.fsm.env
    model, limits = coordinator.controllers[0].collision, coordinator.controllers[0].limits
    count, capacity = len(rows), fsm.arm_path.capacity
    geometry = runtime.scene(coordinator, state)
    held = held_points(state, runtime.points)
    aperture = -state["dof_pos"][:, env.gripper_joint_ids[0]]
    ground = fsm.command_compensation.ground_z
    p_out = state["ee_pos"][rows, None].expand(-1, capacity, -1).clone()
    q_out = state["ee_orn"][rows, None].expand(-1, capacity, -1).clone()
    lengths = torch.ones(count, device=fsm.device, dtype=torch.long)
    valid = torch.zeros(count, device=fsm.device, dtype=torch.bool)
    selected = torch.full_like(lengths, -1)
    selected_tilt = base_end.new_full((count,), -1)
    selected_end = base_end.clone()
    endpoint_count = torch.zeros_like(lengths)
    feasible_count = torch.zeros_like(lengths)
    route_count = torch.zeros_like(lengths)
    heights, distinct = release_height_bank(base_end[:, 2], state["ee_pos"][rows, 2])

    def search(parents, endpoints, quaternions, world, query_mask, angles, ids, route_limit):
        if not len(parents):
            return
        choices = endpoints.shape[1]
        owners = rows[parents].repeat_interleave(choices)
        solution = solve_pose_grid(
            endpoints,
            quaternions,
            state["root_states"][rows[parents]],
            state["dof_pos"][rows[parents]][:, env.arm_joint_ids],
            limits,
            query_mask=query_mask,
        )
        endpoint_count[parents] += query_mask.sum(-1)
        if solution is None:
            return
        margin = torch.minimum(
            solution.arm_joint_positions - limits[:, 0], limits[:, 1] - solution.arm_joint_positions
        ).amin(-1)
        feasible = query_mask & (
            solution.position_error.norm(dim=-1) <= PLANNING_POSITION_TOLERANCE_M
        )
        feasible &= (solution.orientation_error.norm(dim=-1) <= 1e-4) & (margin >= 0)
        scene = CarriedScene(
            geometry.select(rows[parents]),
            held[rows[parents]],
            runtime.point_mask[rows[parents]],
            aperture[rows[parents]],
        )
        collision = CarriedCollision(
            model, held[rows[parents]], runtime.point_mask[rows[parents]], aperture[rows[parents]]
        )
        options = dict(query_mask=feasible, maximum_distance_m=GRASP_CLEARANCE_M + 0.0001)
        closed_gap = collision.gripper_clearance(scene, endpoints, quaternions, **options)
        open_gap = model.gripper_clearance(
            geometry.select(rows[parents]), endpoints, quaternions, **options
        )
        feasible &= (closed_gap >= GRASP_CLEARANCE_M) & (open_gap >= GRASP_CLEARANCE_M)
        if runtime.to_basket:
            inverse = state["root_states"][owners, 3:7].clone()
            inverse[:, 1:] *= -1
            corners = _quat_rotate(
                inverse[:, None],
                endpoints.flatten(0, 1)[:, None] + world - state["root_states"][owners, None, :3],
            )
            mask = runtime.point_mask[owners, :, None]
            lo = corners[..., :2].masked_fill(~mask, torch.inf).amin(1)
            hi = corners[..., :2].masked_fill(~mask, -torch.inf).amax(1)
            feasible &= (
                (
                    (lo >= runtime.basket.floor_lower[:2] + 0.006)
                    & (hi <= runtime.basket.floor_upper[:2] - 0.006)
                )
                .all(-1)
                .reshape_as(feasible)
            )
        feasible_count[parents] += feasible.sum(-1)
        # Prefer low drops and little wrist travel; deterministic ties retain bank order.
        travel = (
            (
                solution.arm_joint_positions
                - state["dof_pos"][rows[parents]][:, env.arm_joint_ids][:, None]
            )
            .square()
            .sum(-1)
        )
        cost = endpoints[..., 2] - base_end[parents, None, 2] + 0.02 * travel + angles[None] / 180
        cost = cost.masked_fill(~feasible, torch.inf)
        ranking = cost.argsort(dim=-1, stable=True)
        for attempt in range(min(route_limit, choices)):
            pending = torch.where(~valid[parents])[0]
            choice = ranking[pending, attempt]
            keep = feasible[pending, choice]
            pending, choice = pending[keep], choice[keep]
            if not len(pending):
                continue
            owner = rows[parents[pending]]
            end, q = endpoints[pending, choice], quaternions[pending, choice]
            local = {
                key: state[key][owner]
                for key in ("root_states", "ee_pos", "ee_orn", "object_state")
            }
            local['ee_pos'], local['ee_orn'] = fsm.ee_path_start(state, owner)
            local["arm_joint_positions"] = state["dof_pos"][owner][:, env.arm_joint_ids]
            carried_scene = CarriedScene(
                geometry.select(owner), held[owner], runtime.point_mask[owner], aperture[owner]
            )
            carried = CarriedCollision(
                model, held[owner], runtime.point_mask[owner], aperture[owner]
            )
            nodes, node_q, _, connected = plan_ee_path(
                local,
                end,
                q,
                limits,
                carried,
                carried_scene,
            )
            path, timed = retime_grasp_approach_batch(
                nodes, node_q, end, float(env.dt), capacity=capacity
            )
            from gr00t.rl.robot_control.ee_planning import sampled_ee_contact_clear
            connected &= sampled_ee_contact_clear(carried, carried_scene, *path, float(env.dt))
            reachable, _ = validate_pick_pose_path(
                *path,
                local["root_states"],
                local["arm_joint_positions"],
                limits,
                feedback_ground_z=ground[owner],
                descent_target_z=end[:, 2],
                start_residual_fade_m=0.05,
            )
            route_count[parents[pending]] += 1
            okay = connected & timed & reachable
            accepted = parents[pending[okay]]
            p_out[accepted], q_out[accepted], lengths[accepted] = (v[okay] for v in path)
            valid[accepted] = True
            selected[accepted] = ids[choice[okay]]
            selected_tilt[accepted] = angles[choice[okay]]
            selected_end[accepted] = end[okay]

    ends = base_end[:, None].expand(-1, HEIGHT_CANDIDATES, -1).clone()
    ends[..., 2] = heights
    q = orientation[rows, None].expand(-1, HEIGHT_CANDIDATES, -1)
    world = base_world[:, None].expand(-1, HEIGHT_CANDIDATES, -1, -1).flatten(0, 1)
    search(
        torch.arange(count, device=fsm.device),
        ends,
        q,
        world,
        distinct,
        base_end.new_zeros(HEIGHT_CANDIDATES),
        torch.arange(HEIGHT_CANDIDATES, device=fsm.device),
        HEIGHT_CANDIDATES,
    )
    pending = torch.where(~valid)[0]
    if len(pending):
        delta, tilt = fallback_wrist_bank(base_end)
        offsets = base_end.new_tensor(
            [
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
        choices = len(offsets) + len(delta)
        owner = rows[pending].repeat_interleave(choices)
        q0 = orientation[rows[pending]]
        wrist = torch.cat(
            (q0[:, None].expand(-1, len(offsets), -1), _quat_multiply(q0[:, None], delta[None])), 1
        )
        local = {
            key: state[key][owner] for key in ("root_states", "ee_pos", "ee_orn", "object_state")
        }
        end, world = release_pose(
            local,
            held[owner],
            runtime.point_mask[owner],
            destination[owner],
            surface[owner],
            wrist.flatten(0, 1),
            model,
            ground_z=ground[owner],
        )
        end = end.reshape(len(pending), choices, 3)
        end[:, : len(offsets), :2] += offsets
        end[..., 2] = torch.maximum(end[..., 2], heights[pending, -1:])
        search(
            pending,
            end,
            wrist,
            world,
            torch.ones_like(end[..., 0], dtype=torch.bool),
            torch.cat((tilt.new_zeros(len(offsets)), tilt)),
            torch.arange(HEIGHT_CANDIDATES, HEIGHT_CANDIDATES + choices, device=fsm.device),
            FALLBACK_ROUTE_LIMIT,
        )
    return (
        (p_out, q_out, lengths),
        valid,
        {
            "selected_release_candidate": selected,
            "placement_tilt_deg": selected_tilt,
            "release_position_world_m": selected_end,
            "release_height_above_ground_m": selected_end[:, 2] - ground[rows],
            "release_height_raise_m": selected_end[:, 2] - base_end[:, 2],
            "release_endpoint_candidates": endpoint_count,
            "release_feasible_endpoint_count": feasible_count,
            "release_path_attempts": route_count,
        },
    )
