"""Rule-constrained grasp targets and reachability-aware staging trajectories."""

import torch

from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.pick.grasp_rules import grasp_orientation, placement_profile
from gr00t.rl.pick.planning import retime_grasp_approach_batch
from gr00t.rl.pick.pocket import gripper_pocket_geometry
from gr00t.rl.pick.pregrasp_path import plan_pregrasp_path, retime_pregrasp


def object_bounds_in_tool(state, q, points, mask, *, relative_to_ee=False):
    world = _quat_rotate(state["object_state"][:, None, 3:7], points)
    if relative_to_ee:
        world = world + state["object_state"][:, None, :3] - state["ee_pos"][:, None]
    inverse = q.clone()
    inverse[:, 1:] *= -1
    local = _quat_rotate(inverse[:, None], world)
    lower = local.masked_fill(~mask[..., None], torch.inf).amin(1)
    upper = local.masked_fill(~mask[..., None], -torch.inf).amax(1)
    return lower, upper


def plan_rule_grasp(
    state,
    points,
    mask,
    ground_z,
    limits,
    collision,
    geometry,
    dt,
    *,
    capacity=4096,
    transit_geometry=None,
    force_top_down=False,
    pregrasp_standoff_m=0.08,
    require_reachability=False,
):
    """Generate only the pregrasp path; do not compute an insertion endpoint here."""
    profile = placement_profile(
        points, mask, state["object_state"][:, :3], state["object_state"][:, 3:7], ground_z
    )
    if force_top_down:
        profile.update(
            side_allowed=torch.zeros_like(profile["top_allowed"]),
            top_allowed=torch.ones_like(profile["top_allowed"]),
            mode_available=torch.ones_like(profile["top_allowed"]),
            preferred_mode=torch.zeros_like(profile["preferred_mode"]),
        )
    # Placement eligibility is established during scene generation. Keep the
    # preferred permitted direction, without trying another after a predicted failure.
    q, angles = grasp_orientation(state, profile, profile["top_allowed"])
    lower, upper = object_bounds_in_tool(state, q, points, mask)
    pocket = gripper_pocket_geometry(str(q.device), q.dtype)
    relative = -(lower + upper) / 2
    # Centre across the finger width and align the object with the fixed inner
    # jaw plane. The leading tip stops 8 cm before the nearest object surface.
    relative[:, 0] = pocket["front_x"] + pregrasp_standoff_m - lower[:, 0]
    relative[:, 2] = pocket["fixed_plane_z"] - lower[:, 2]
    pregrasp = state["object_state"][:, :3] - _quat_rotate(q, relative)
    # Pregrasp is a staging pose, not the final low capture pose. Keep ground
    # top-grasps above the standing policy's low-height saturation; insertion
    # will compute and execute the remaining axial travel after arrival.
    extra_standoff = torch.where(
        profile["top_allowed"], (ground_z + 0.30 - pregrasp[:, 2]).clamp_min(0), 0
    )
    pregrasp[:, 2] += extra_standoff
    reachability = {}
    transit_scene = geometry if transit_geometry is None else transit_geometry
    if require_reachability:
        from gr00t.rl.pick.reachable_pregrasp import reachable_pregrasp_position

        pregrasp, reachability = reachable_pregrasp_position(
            state, pregrasp, q, limits, collision, transit_scene
        )
    knots, rotations, waypoint_count, found, turns = plan_pregrasp_path(
        state,
        pregrasp,
        q,
        limits,
        collision,
        transit_scene,
        rotation_rule=angles,
        **({"require_reachability": True} if require_reachability else {}),
    )
    if require_reachability:
        candidates = reachability.pop("candidate_positions")
        costs = reachability.pop("candidate_cost").clone()
        chosen = reachability["pregrasp_selected_candidate"].clone()
        owner = torch.arange(len(pregrasp), device=pregrasp.device)
        costs[owner, chosen.clamp_min(0)] = torch.inf
        # A reachable endpoint can still have a blocked transit. Try the next
        # staging choices in pooled batches before declaring planning failure.
        for _ in range(3):
            rows = torch.where(~found & torch.isfinite(costs).any(-1))[0]
            if not len(rows):
                break
            choice = costs[rows].argmin(-1)
            goal = candidates[rows, choice]
            local = {key: value[rows] for key, value in state.items()}
            scene = transit_scene.select(rows)
            alternate = plan_pregrasp_path(
                local, goal, q[rows], limits, collision, scene,
                rotation_rule={key: value[rows] for key, value in angles.items()},
                require_reachability=True,
            )
            kp, kq, length, ok, progress = alternate
            good = rows[ok]
            knots[good], rotations[good], waypoint_count[good], turns[good] = (
                kp[ok], kq[ok], length[ok], progress[ok]
            )
            pregrasp[good] = goal[ok]
            chosen[good] = choice[ok]
            found[good] = True
            costs[rows, choice] = torch.inf
        reachability["pregrasp_selected_candidate"] = chosen
        reachability["pregrasp_position_adjustment_m"] = (
            pregrasp - reachability["nominal_pregrasp_position_world_m"]
        )
    path = retime_pregrasp(knots, turns, angles, dt, capacity=capacity)
    return path, {
        **profile,
        **angles,
        **reachability,
        "pregrasp_position_world_m": pregrasp,
        "pregrasp_orientation_world_wxyz": q,
        "pregrasp_tip_standoff_m": pregrasp_standoff_m + extra_standoff,
        "transit_collision_free_route_found": found,
        "transit_waypoint_count": waypoint_count,
        "selected_mode": angles["mode"],
        "selection_policy": "placement_rules_with_reachable_staging_and_transit",
    }


def plan_axial_insertion(state, points, mask, dt, *, capacity=4096, collision=None, geometry=None):
    """Static depth comparison after opening; align before axial extension."""
    from gr00t.rl.pick.insertion import search_insertion_with_tilt

    goal, alignment, diagnostics = search_insertion_with_tilt(
        state, points, mask, collision=collision, geometry=geometry
    )
    q = diagnostics["grasp_orientation_world_wxyz"]
    path, _ = retime_grasp_approach_batch(
        torch.stack((state["ee_pos"], alignment), 1),
        torch.stack((state["ee_orn"], q), 1),
        alignment,
        dt,
        capacity=capacity,
        transit_speed_m_s=0.025,
        capture_speed_m_s=0.025,
    )
    diagnostics["insertion_start_world_m"] = state["ee_pos"].clone()
    diagnostics["length_source"] = "actual_ee_and_object_after_opening_static_50_depths"
    return path, diagnostics
