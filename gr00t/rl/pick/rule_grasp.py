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
        points, mask, state["object_state"][:, :3], state["object_state"][:, 3:7], ground_z, prefer_planar_capture=True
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
    from gr00t.rl.pick.straight_insertion import insertion_start
    pregrasp, start_detail = insertion_start(
        state, points, mask, q, pregrasp_standoff_m, collision,
        basket=getattr(geometry, 'basket_model', None) if force_top_down else None,
    )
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
        from gr00t.rl.pick.pregrasp_search import search_pregrasp
        path, searched = search_pregrasp(
            state, points, mask, ground_z, q, profile, limits, collision,
            transit_scene, dt, capacity=capacity, standoff=pregrasp_standoff_m,
            basket=force_top_down,
        )
        return path, {**profile, **{f"nominal_{k}": v for k, v in start_detail.items()}, **angles, **searched,
                      "pregrasp_tip_standoff_m": pregrasp_standoff_m + extra_standoff,
                      "selected_mode": angles["mode"]}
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
    path = retime_pregrasp(knots, turns, angles, dt, capacity=capacity)

    return path, {
        **profile,
        **start_detail,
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


def plan_axial_insertion(state, points, mask, dt, *, capacity=4096, collision=None, geometry=None, target_geometry=None):
    """Publish one straight line from the measured start after opening."""
    from gr00t.rl.pick.straight_insertion import plan_straight_insertion
    return plan_straight_insertion(state, points, mask, dt, capacity=capacity,
                                   collision=collision, target_geometry=target_geometry)
