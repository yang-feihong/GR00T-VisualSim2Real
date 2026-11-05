"""External pregrasp and axial insertion generation, without post-plan rejection."""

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
    knots, rotations, waypoint_count, found, turns = plan_pregrasp_path(
        state,
        pregrasp,
        q,
        limits,
        collision,
        geometry if transit_geometry is None else transit_geometry,
        rotation_rule=angles,
    )
    path = retime_pregrasp(knots, turns, angles, dt, capacity=capacity)
    return path, {
        **profile,
        **angles,
        "pregrasp_position_world_m": pregrasp,
        "pregrasp_orientation_world_wxyz": q,
        "pregrasp_tip_standoff_m": pregrasp_standoff_m + extra_standoff,
        "transit_collision_free_route_found": found,
        "transit_waypoint_count": waypoint_count,
        "selected_mode": angles["mode"],
        "selection_policy": "placement_rules_generate_and_execute_no_post_plan_filters",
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
