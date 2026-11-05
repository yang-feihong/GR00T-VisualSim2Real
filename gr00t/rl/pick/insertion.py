"""One-dimensional static jaw support search and measured closing feedback."""

import torch

from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.pick.grasp_clearance import GRASP_CLEARANCE_M
from gr00t.rl.pick.grasp_quality import first_closing_contact
from gr00t.rl.pick.pocket import gripper_contact_profiles, gripper_pocket_geometry

DEPTH_SAMPLES = 50
ENTRY_MARGIN_M = 0.0015


def object_opening_angle(state, points, mask):
    """Open enough for the current closing-direction width plus 12mm space."""
    local, _ = tool_cloud(state, points, mask)
    width = local[..., 2].masked_fill(~mask, -torch.inf).amax(-1) - local[..., 2].masked_fill(
        ~mask, torch.inf
    ).amin(-1)
    pocket = gripper_pocket_geometry(str(local.device), local.dtype)
    lever = pocket["front_x"].clamp_min(0.03)
    ratio = ((width + 0.012) / lever).clamp(0, torch.sin(pocket["open_angle"]))
    return torch.asin(ratio).clamp_min(0.35)


def tool_cloud(state, points, mask):
    inverse = state["ee_orn"].clone()
    inverse[:, 1:] *= -1
    local = _quat_rotate(
        inverse[:, None], _quat_rotate(state["object_state"][:, None, 3:7], points)
    )
    first = mask.long().argmax(-1)
    valid = local.gather(1, first[:, None, None].expand(-1, 1, 3))
    local = torch.where(mask[..., None], local, valid)
    relative = _quat_rotate(inverse, state["object_state"][:, :3] - state["ee_pos"])
    return local, relative


def moving_gap(local, centers, angle, profiles):
    if local.is_cuda:
        from gr00t.rl.pick.contact_profile_kernel import moving_profile_minimum

        return moving_profile_minimum(local, centers, angle, profiles.maps["moving"])
    extra = angle.ndim - centers.ndim + 1
    points = (local[:, :, None] + centers[..., None, :]).reshape(
        *centers.shape[:-1], *((1,) * extra), local.shape[-2], 3
    )
    c, s = angle.cos()[..., None], angle.sin()[..., None]
    x = points[..., 0] * c + points[..., 2] * s
    z = -points[..., 0] * s + points[..., 2] * c
    height, _, valid = profiles.sample(
        "moving", torch.stack((x, points[..., 1].expand_as(x)), -1), normals=False
    )
    return (height - z).masked_fill(~valid, torch.inf).amin(-1)


def fixed_touch(local, centers, profiles):
    if local.is_cuda:
        from gr00t.rl.pick.contact_profile_kernel import fixed_profile_centers

        return fixed_profile_centers(local, centers, profiles.maps["fixed"])
    p = local[:, :, None] + centers[..., None, :]
    height, _, valid = profiles.sample("fixed", p[..., :2], normals=False)
    required = (height - p[..., 2]).masked_fill(~valid, -torch.inf).amax(-1)
    result = centers.clone()
    result[..., 2] += torch.where(torch.isfinite(required), required, 0)
    return result, torch.isfinite(required)


def jaw_gaps(state, points, mask, aperture):
    """Signed actual gaps in the closing plane, using fixed object orientation."""
    local, relative = tool_cloud(state, points, mask)
    profiles = gripper_contact_profiles(str(local.device))
    centers = relative[:, None, None]
    touching, valid = fixed_touch(local[:, None], centers * centers.new_tensor([1, 1, 0]), profiles)
    # fixed_touch computes absolute object Z for first fixed-jaw contact.
    fixed = relative[:, 2] - touching[:, 0, 0, 2]
    moving = moving_gap(local[:, None], centers, aperture[:, None, None], profiles)[:, 0, 0]
    return torch.stack((fixed, moving), -1).masked_fill(~valid[:, 0, 0, None], torch.inf)


def balanced_placement(state, local, centers, pocket, profiles, collision=None):
    q = state["ee_orn"]
    opening_angle = state.get("open_angle", pocket["open_angle"])
    if torch.is_tensor(opening_angle) and opening_angle.ndim:
        opening_angle = opening_angle[:, None, None]
    # For horizontal side entry, fit the jaw width above the support plane.
    # This is transverse placement, independent of the 1-D depth candidates.
    if collision is not None and "support_z" in state:
        fixed_surface, moving_surface = collision._gripper_local_surfaces(state["ee_pos"])
        surface = torch.cat((fixed_surface, moving_surface))
        shape_low_z = _quat_rotate(q[:, None], surface[None])[..., 2].amin(-1)
        tool_y = _quat_rotate(q, q.new_tensor([0, 1, 0]))
        side = _quat_rotate(q, q.new_tensor([1, 0, 0]))[:, 2].abs() < 0.1
        # A preliminary balanced Z estimate determines the independent width
        # shift needed to keep the lowest open-jaw point above its support.
        provisional, _ = fixed_touch(local[:, None], centers, profiles)
        gap = moving_gap(local[:, None], provisional, centers[..., 0] * 0 + opening_angle, profiles)
        provisional[..., 2] += torch.nan_to_num(gap, posinf=0).clamp_min(0) / 2
        world = state["object_state"][:, None, :3] - _quat_rotate(q[:, None], provisional[:, 0])
        deficit = (
            state["support_z"][:, None]
            + GRASP_CLEARANCE_M
            + 0.001
            - world[..., 2]
            - shape_low_z[:, None]
        ).clamp_min(0)
        # Use the signed lateral axis, including robots facing either way.
        denominator = torch.where(tool_y[:, 2:3].abs() > 0.1, tool_y[:, 2:3], 1)
        shift = torch.where(side[:, None], deficit / denominator, 0)
        centers[:, 0, :, 1] -= shift
    touching, fixed_valid = fixed_touch(local[:, None], centers, profiles)
    opening = centers[..., 0] * 0 + opening_angle
    open_gap = moving_gap(local[:, None], touching, opening, profiles)
    # Place the open gripper on both sides with equal initial gaps. No contact
    # is requested during alignment or extension. Bisection is parallel in D.
    lower = touching[..., 2].clone()
    upper = lower + torch.nan_to_num(open_gap, posinf=0).clamp_min(0) + 0.05
    balanced = touching.clone()
    for _ in range(16):
        mid = (lower + upper) / 2
        balanced[..., 2] = mid
        mg = moving_gap(local[:, None], balanced, opening, profiles)
        fg = mid - touching[..., 2]
        lower = torch.where(mg > fg, mid, lower)
        upper = torch.where(mg > fg, upper, mid)
    balanced[..., 2] = (lower + upper) / 2
    return balanced, touching, fixed_valid, opening, open_gap



def insertion_path_clearance(state, rows, goals, alignments, aperture, collision, geometry):
    """Batch alignment and straight extension, with bounded GPU query workspace."""
    from gr00t.rl.auto_open.planning_geometry import _slerp

    fractions = torch.linspace(0, 1, 65, device=goals.device)
    result = goals.new_empty(len(rows))
    # Tile the working set, not individual poses or depth samples.
    for offset in range(0, len(rows), 256):
        selected = rows[offset:offset + 256]
        end = goals[offset:offset + 256]
        start = alignments[offset:offset + 256]
        q = state["ee_orn"][selected]
        original_q = state["path_start_orn"][selected]
        align_p = state["ee_pos"][selected, None] + fractions[None, :, None] * (
            start - state["ee_pos"][selected]
        )[:, None]
        align_q = _slerp(
            original_q[:, None].expand(-1, 65, -1), q[:, None].expand(-1, 65, -1),
            fractions[None].expand(len(selected), -1),
        )
        extend_p = start[:, None] + fractions[None, :, None] * (end - start)[:, None]
        positions = torch.cat((align_p, extend_p), 1)
        orientations = torch.cat((align_q, q[:, None].expand(-1, 65, -1)), 1)
        clear = collision.gripper_pose_clearance(
            geometry.select(selected), positions, orientations,
            aperture[selected, None].expand(-1, 130),
        ).amin(-1)
        result[offset:offset + len(selected)] = clear
    return result


def filter_depth_paths(state, valid, goals, depths, axis, aperture, collision, geometry):
    """Find each axis's deepest feasible path, checking all unresolved axes together."""
    valid = valid.clone()
    completed = torch.zeros(len(valid), device=valid.device, dtype=torch.bool)
    path_clear = depths.new_full((len(valid),), torch.nan)
    indices = torch.arange(DEPTH_SAMPLES, device=valid.device)
    for _ in range(DEPTH_SAMPLES):
        rows = ((~completed) & valid.any(-1)).nonzero().flatten()
        if not len(rows):
            break
        selected = indices.expand(len(rows), -1).masked_fill(~valid[rows], -1).amax(-1)
        end = goals[rows, selected]
        start = end - depths[rows, selected, None] * axis[rows]
        clear = insertion_path_clearance(state, rows, end, start, aperture, collision, geometry)
        passed = clear >= GRASP_CLEARANCE_M
        path_clear[rows] = clear
        completed[rows[passed]] = True
        # A blocked deepest path does not discard a shallower feasible depth.
        valid[rows[~passed], selected[~passed]] = False
    return valid, path_clear

def search_insertion_depth(state, points, mask, *, collision=None, geometry=None):
    """Batch 50 depths; allow closing-direction translation but no object rotation."""
    local, relative = tool_cloud(state, points, mask)
    q = state["ee_orn"]
    pocket = gripper_pocket_geometry(str(local.device), local.dtype)
    profiles = gripper_contact_profiles(str(local.device))
    low = local.masked_fill(~mask[..., None], torch.inf).amin(1)
    high = local.masked_fill(~mask[..., None], -torch.inf).amax(1)
    # back_x includes an old 10mm overhang allowance; use the physical root.
    root_x = pocket["back_x"] + 0.010
    near = relative[:, 0] + low[:, 0]
    minimum = (near - pocket["front_x"] + ENTRY_MARGIN_M).clamp_min(0)
    maximum = near - root_x - GRASP_CLEARANCE_M
    # Bound the sampling interval itself by the support plane, before the
    # fifty support comparisons. A pose on the physical root bound provides
    # the lateral placement; top entry then has an analytic plane intersection.
    if collision is not None and "support_z" in state:
        axis = _quat_rotate(q, q.new_tensor([1, 0, 0]))
        fixed_surface, moving_surface = collision._gripper_local_surfaces(state["ee_pos"])
        surface = torch.cat((fixed_surface, moving_surface))
        bottom_offset = _quat_rotate(q[:, None], surface[None])[..., 2].amin(-1)
        for _ in range(3):
            end_centers = local.new_zeros(len(local), 1, 1, 3)
            end_centers[:, 0, 0, 0] = relative[:, 0] - maximum
            end_centers[:, 0, 0, 1] = -(low[:, 1] + high[:, 1]) / 2
            end_balanced, _, _, _, _ = balanced_placement(
                state, local, end_centers, pocket, profiles, collision
            )
            end_goal = state["object_state"][:, :3] - _quat_rotate(q, end_balanced[:, 0, 0])
            deficit = (
                state["support_z"] + GRASP_CLEARANCE_M + 0.0002 - end_goal[:, 2] - bottom_offset
            )
            limit = maximum - deficit / (-axis[:, 2]).clamp_min(0.1)
            maximum = torch.where(axis[:, 2] < -0.9, torch.minimum(maximum, limit), maximum)
    fractions = torch.linspace(0, 1, DEPTH_SAMPLES, device=local.device)
    depths = minimum[:, None] + (maximum - minimum).clamp_min(0)[:, None] * fractions
    centers = local.new_zeros(len(local), 1, DEPTH_SAMPLES, 3)
    centers[:, 0, :, 0] = relative[:, :1] - depths
    centers[:, 0, :, 1] = -(low[:, 1] + high[:, 1])[:, None] / 2
    balanced, touching, fixed_valid, opening, open_gap = balanced_placement(
        state, local, centers, pocket, profiles, collision
    )
    closed_gap = moving_gap(local[:, None], touching, opening * 0, profiles)
    if local.is_cuda:
        from gr00t.rl.pick.contact_profile_kernel import first_profile_contact

        angle = first_profile_contact(local[:, None], touching, opening, profiles.maps["moving"])
    else:
        angle = first_closing_contact(
            opening, lambda a: moving_gap(local[:, None], touching, a, profiles)
        )
    goals = state["object_state"][:, None, :3] - _quat_rotate(q[:, None], balanced[:, 0])
    touching_goals = state["object_state"][:, None, :3] - _quat_rotate(q[:, None], touching[:, 0])
    env_clear = depths.new_full(depths.shape, torch.inf)
    if collision is not None and geometry is not None:
        orientations = q[:, None].expand(-1, DEPTH_SAMPLES, -1)
        env_clear = collision.gripper_pose_clearance(geometry, goals, orientations, opening[:, 0])
        # Cover the static closing sweep, translating from balanced opening to
        # fixed contact; never treat the object or its support as another jaw.
        for fraction in (0.25, 0.5, 0.75, 1.0):
            pose = goals + fraction * (touching_goals - goals)
            aperture = opening[:, 0] + fraction * (angle[:, 0] - opening[:, 0])
            env_clear = torch.minimum(
                env_clear, collision.gripper_pose_clearance(geometry, pose, orientations, aperture)
            )
    bilateral = (
        fixed_valid[:, 0]
        & torch.isfinite(closed_gap[:, 0])
        & (closed_gap[:, 0] <= 0)
        & (open_gap[:, 0] >= ENTRY_MARGIN_M)
    )
    valid = bilateral & (env_clear >= GRASP_CLEARANCE_M) & (maximum >= minimum)[:, None]
    axis = _quat_rotate(q, q.new_tensor([1, 0, 0]))
    path_clear = depths.new_full((len(local),), torch.nan)
    if collision is not None and geometry is not None and "path_start_orn" in state:
        valid, path_clear = filter_depth_paths(
            state, valid, goals, depths, axis, opening[:, 0, 0], collision, geometry
        )
    selected = (
        torch.arange(DEPTH_SAMPLES, device=local.device)
        .expand_as(depths)
        .masked_fill(~valid, -1)
        .amax(-1)
    )
    found = selected >= 0
    safe = selected.clamp_min(0)
    rows = torch.arange(len(local), device=local.device)
    goal = goals[rows, safe]
    axis = _quat_rotate(q, q.new_tensor([1, 0, 0]))
    distance = depths[rows, safe]
    # Side adjustment is perpendicular to the actual tool's extension axis.
    alignment = goal - distance[:, None] * axis
    return (
        goal,
        alignment,
        {
            "opening_angle_rad": opening[:, 0, 0],
            "depth_samples_m": depths,
            "depth_bilateral_support": bilateral,
            "depth_environment_clearance_m": env_clear,
            "depth_valid": valid,
            "depth_selected_index": selected,
            "depth_search_found": found,
            "depth_minimum_m": minimum,
            "depth_maximum_m": maximum,
            "insertion_distance_m": distance,
            "object_entry_depth_m": pocket["front_x"] - near + distance,
            "object_axis_extent_m": high[:, 0] - low[:, 0],
            "insertion_path_clearance_m": path_clear,
            "predicted_contact_aperture_rad": angle[:, 0][rows, safe],
            "fixed_contact_ee_position_world_m": touching_goals[rows, safe],
            "lateral_alignment_world_m": alignment,
            "insertion_axis_world": axis,
            "grasp_goal_world_m": goal,
            "grasp_orientation_world_wxyz": q.clone(),
            "object_position_at_insertion_m": state["object_state"][:, :3].clone(),
            "selection_policy": "50_static_depths_lateral_free_deepest_bilateral_support",
        },
    )


def search_insertion_with_tilt(state, points, mask, *, collision=None, geometry=None):
    """Compare 0-20 degree axes from the outset; maximize physical object entry."""
    from gr00t.rl.auto_open.motion_math import _quat_multiply

    count = len(points)
    tilt = torch.cat((points.new_zeros(1), points.new_tensor([5, 10, 15, 20]).repeat_interleave(16)))
    azimuth = torch.cat((points.new_zeros(1), torch.arange(16, device=points.device, dtype=points.dtype).repeat(4) * (2 * torch.pi / 16)))
    half = tilt * (torch.pi / 360)
    delta = torch.stack((half.cos(), half * 0, half.sin() * azimuth.cos(), half.sin() * azimuth.sin()), -1)
    choices = len(tilt)
    owners = torch.arange(count, device=points.device).repeat_interleave(choices)
    candidate = {
        key: value[owners]
        for key, value in state.items()
        if torch.is_tensor(value) and value.ndim and value.shape[0] == count
    }
    candidate["path_start_orn"] = candidate["ee_orn"].clone()
    candidate["ee_orn"] = _quat_multiply(candidate["ee_orn"], delta.repeat(count, 1))
    scene = geometry.select(owners) if geometry is not None else None
    end, start, report = search_insertion_depth(
        candidate, points[owners], mask[owners], collision=collision, geometry=scene
    )
    valid = report["depth_search_found"].reshape(count, choices)
    entries = report["object_entry_depth_m"].reshape(count, choices)
    deepest = entries.masked_fill(~valid, -torch.inf).amax(-1)
    # Only exact-depth ties prefer a smaller tilt. Clearance breaks remaining ties.
    eligible = valid & (entries == deepest[:, None])
    angles = tilt[None].expand(count, -1)
    smallest = angles.masked_fill(~eligible, torch.inf).amin(-1)
    eligible &= angles == smallest[:, None]
    index = report["depth_selected_index"].clamp_min(0)
    clearance = report["depth_environment_clearance_m"].gather(1, index[:, None])[:, 0]
    clearance = clearance.reshape(count, choices)
    selected = clearance.masked_fill(~eligible, -torch.inf).argmax(-1)
    source = torch.arange(count, device=points.device) * choices + selected
    diagnostics = {
        key: value[source] if torch.is_tensor(value) and value.ndim and value.shape[0] == len(owners) else value
        for key, value in report.items()
    }
    found = valid.any(-1)
    entry = diagnostics["object_entry_depth_m"]
    extent = diagnostics["object_axis_extent_m"]
    shallow = found & (entry < 0.03) & (entry < extent * 0.25)
    diagnostics.update(
        depth_search_found=found & ~shallow,
        depth_geometry_found=found,
        entry_depth_too_shallow=shallow,
        minimum_object_entry_depth_m=torch.minimum(entry.new_full(entry.shape, 0.03), extent * 0.25),
        axis_tilt_used=tilt[selected] > 0,
        axis_tilt_angle_deg=tilt[selected],
        axis_tilt_candidate_count=torch.full((count,), choices, device=points.device, dtype=torch.long),
        axis_tilt_candidate_valid=valid,
        axis_candidate_entry_depth_m=entries,
        axis_tilt_path_clearance_m=diagnostics["insertion_path_clearance_m"],
        selection_policy="all_65_axes_50_depths_maximum_object_entry",
    )
    return end[source], start[source], diagnostics
