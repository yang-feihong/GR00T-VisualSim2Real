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


def insertion_path_samples(state, rows, goals, alignments, *, samples=65, sample_indices=None):
    """The same exact alignment/extension samples for anchors and full paths."""
    from gr00t.rl.auto_open.planning_geometry import _slerp

    if sample_indices is not None:
        indices = torch.as_tensor(sample_indices, device=goals.device)
        fraction = torch.linspace(0, 1, 65, device=goals.device)[indices % 65]
        alignment = (indices < 65)[None, :, None]
        measured = state["ee_pos"][rows]
        start = torch.where(alignment, measured[:, None], alignments[:, None])
        end = torch.where(alignment, alignments[:, None], goals[:, None])
        q = state["ee_orn"][rows, None].expand(-1, len(indices), -1)
        original = state["path_start_orn"][rows, None].expand_as(q)
        return (
            start + fraction[None, :, None] * (end - start),
            torch.where(alignment, _slerp(original, q, fraction[None]), q),
        )
    fractions = torch.linspace(0, 1, samples, device=goals.device)
    q = state["ee_orn"][rows]
    original_q = state["path_start_orn"][rows]
    measured = state["ee_pos"][rows]
    align_p = measured[:, None] + fractions[None, :, None] * (alignments - measured)[:, None]
    align_q = _slerp(
        original_q[:, None].expand(-1, samples, -1),
        q[:, None].expand(-1, samples, -1),
        fractions[None].expand(len(rows), -1),
    )
    extend_p = alignments[:, None] + fractions[None, :, None] * (goals - alignments)[:, None]
    return (
        torch.cat((align_p, extend_p), 1),
        torch.cat((align_q, q[:, None].expand(-1, samples, -1)), 1),
    )


def insertion_path_reachable(state, rows, positions, orientations):
    """Use the unchanged publication tolerances, including low-height feedback."""
    from gr00t.rl.pick.whole_body_reachability import validate_pick_pose_path

    return validate_pick_pose_path(
        positions,
        orientations,
        torch.full((len(rows),), positions.shape[1], device=positions.device, dtype=torch.long),
        state["root_states"][rows],
        state["arm_joint_positions"][rows],
        state["arm_joint_limits"][rows],
        **(
            {"feedback_ground_z": state["low_target_feedback_ground_z"][rows]}
            if "low_target_feedback_ground_z" in state
            else {}
        ),
    )[0]


def insertion_path_clearance(state, rows, goals, alignments, aperture, collision, geometry):
    """Reject unreachable paths before doing their dense surface queries."""
    result = goals.new_empty(len(rows))
    for offset in range(0, len(rows), 256):
        selected = rows[offset : offset + 256]
        positions, orientations = insertion_path_samples(
            state, selected, goals[offset : offset + 256], alignments[offset : offset + 256]
        )
        reachable = torch.ones(len(selected), device=goals.device, dtype=torch.bool)
        if "arm_joint_limits" in state:
            reachable = insertion_path_reachable(state, selected, positions, orientations)
        good = torch.where(reachable)[0]
        clear = goals.new_full((len(selected),), -torch.inf)
        if len(good):
            clear[good] = collision.gripper_pose_clearance(
                geometry.select(selected[good]),
                positions[good],
                orientations[good],
                aperture[selected[good], None].expand(-1, positions.shape[1]),
                maximum_distance_m=GRASP_CLEARANCE_M + 0.0001,
            ).amin(-1)
        result[offset : offset + len(selected)] = clear
    return result


def filter_depth_anchors(state, valid, goals, depths, axis):
    """Cheap exact-subset rejection before contact sweeps or dense path checks."""
    valid = valid.clone()
    if "arm_joint_limits" in state:
        owner, depth = torch.where(valid)
        if len(owner):
            end = goals[owner, depth]
            start = end - depths[owner, depth, None] * axis[owner]
            positions, orientations = insertion_path_samples(state, owner, end, start, samples=2)
            admissible = insertion_path_reachable(state, owner, positions, orientations)
            valid[owner, depth] &= admissible
        # Inspect an exact subset of the existing 130 samples for all depths
        # together. Interior workspace failures otherwise repeat 50 full IKs.
        owner, depth = torch.where(valid)
        if len(owner):
            end = goals[owner, depth]
            start = end - depths[owner, depth, None] * axis[owner]
            subset = list(range(0, 65, 8)) + list(range(65, 130, 8))
            positions, orientations = insertion_path_samples(
                state, owner, end, start, sample_indices=subset
            )
            admissible = insertion_path_reachable(state, owner, positions, orientations)
            valid[owner, depth] &= admissible
    return valid


def filter_depth_paths(
    state, valid, goals, depths, axis, aperture, collision, geometry, *, anchors_checked=False
):
    """Find each axis's deepest feasible path, checking all unresolved axes together."""
    valid = (
        valid.clone()
        if anchors_checked
        else filter_depth_anchors(state, valid, goals, depths, axis)
    )
    completed = torch.zeros(len(valid), device=valid.device, dtype=torch.bool)
    path_clear = depths.new_full((len(valid),), -torch.inf)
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


def nominal_insertion_direction(orientation):
    """Freeze translation before wrist tilt; top entry is exactly world down."""
    tool_axis = _quat_rotate(orientation, orientation.new_tensor([1, 0, 0]))
    horizontal = tool_axis.clone()
    horizontal[:, 2] = 0
    horizontal = horizontal / horizontal.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    down = torch.zeros_like(tool_axis)
    down[:, 2] = -1
    return torch.where((tool_axis[:, 2] < -0.7)[:, None], down, horizontal)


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
        # This bound varies local pocket depth; translation is fixed separately.
        shape_axis = _quat_rotate(q, q.new_tensor([1, 0, 0]))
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
            limit = maximum - deficit / (-shape_axis[:, 2]).clamp_min(0.1)
            maximum = torch.where(shape_axis[:, 2] < -0.9, torch.minimum(maximum, limit), maximum)
    fractions = torch.linspace(0, 1, DEPTH_SAMPLES, device=local.device)
    depths = minimum[:, None] + (maximum - minimum).clamp_min(0)[:, None] * fractions
    centers = local.new_zeros(len(local), 1, DEPTH_SAMPLES, 3)
    centers[:, 0, :, 0] = relative[:, :1] - depths
    centers[:, 0, :, 1] = -(low[:, 1] + high[:, 1])[:, None] / 2
    balanced, touching, fixed_valid, opening, open_gap = balanced_placement(
        state, local, centers, pocket, profiles, collision
    )
    closed_gap = moving_gap(local[:, None], touching, opening * 0, profiles)
    goals = state["object_state"][:, None, :3] - _quat_rotate(q[:, None], balanced[:, 0])
    touching_goals = state["object_state"][:, None, :3] - _quat_rotate(q[:, None], touching[:, 0])
    bilateral = (
        fixed_valid[:, 0]
        & torch.isfinite(closed_gap[:, 0])
        & (closed_gap[:, 0] <= 0)
        & (open_gap[:, 0] >= ENTRY_MARGIN_M)
    )
    valid = bilateral & (maximum >= minimum)[:, None]
    depth_admissible = torch.ones_like(valid)
    if "arm_joint_limits" in state:
        from gr00t.rl.auto_open.pose_planning import pose_target_admissible, solve_pose_grid

        inverse = solve_pose_grid(
            goals.double(),
            q[:, None].expand(-1, DEPTH_SAMPLES, -1).double(),
            state["root_states"].double(),
            state["arm_joint_positions"].double(),
            state["arm_joint_limits"].double(),
            query_mask=valid,
            deduplicate_requests=True,
        )
        if inverse is None:
            depth_admissible = torch.zeros_like(valid)
        else:
            depth_admissible = pose_target_admissible(
                inverse.position_error,
                inverse.orientation_error,
                goals,
                ground_z=state.get("low_target_feedback_ground_z"),
            )
        valid &= depth_admissible
    axis = state.get("insertion_axis_world")
    if axis is None:
        axis = nominal_insertion_direction(state.get("path_start_orn", q))
    # Separate transverse alignment from forward travel in WORLD coordinates.
    # Candidate pocket depths describe gripper geometry, not the translation
    # distance when a tilted jaw requires a lateral placement adjustment.
    travel_depths = ((goals - state["ee_pos"][:, None]) * axis[:, None]).sum(-1)
    valid &= travel_depths >= 0
    anchors_checked = "path_start_orn" in state and "arm_joint_limits" in state
    if anchors_checked:
        valid = filter_depth_anchors(state, valid, goals, travel_depths, axis)
    # Closing angle is irrelevant for already rejected axes. Keep all original
    # point and angle samples for axes that can still yield an executable plan.
    angle = opening.clone()
    active_axes = torch.where(valid.any(-1))[0]
    if len(active_axes):
        if local.is_cuda:
            from gr00t.rl.pick.contact_profile_kernel import first_profile_contact

            angle[active_axes] = first_profile_contact(
                local[active_axes, None],
                touching[active_axes],
                opening[active_axes],
                profiles.maps["moving"],
            )
        else:
            angle[active_axes] = first_closing_contact(
                opening[active_axes],
                lambda a: moving_gap(local[active_axes, None], touching[active_axes], a, profiles),
            )
    env_clear = depths.new_full(depths.shape, torch.inf)
    if collision is not None and geometry is not None:
        orientations = q[:, None].expand(-1, DEPTH_SAMPLES, -1)
        options = dict(query_mask=valid, maximum_distance_m=GRASP_CLEARANCE_M + 0.0001)
        env_clear = collision.gripper_pose_clearance(
            geometry, goals, orientations, opening[:, 0], **options
        )
        # Preserve every static closing-sweep sample, with a threshold-sized
        # query radius. Larger distances matter only for final exact-depth ties.
        for fraction in (0.25, 0.5, 0.75, 1.0):
            pose = goals + fraction * (touching_goals - goals)
            aperture = opening[:, 0] + fraction * (angle[:, 0] - opening[:, 0])
            env_clear = torch.minimum(
                env_clear,
                collision.gripper_pose_clearance(geometry, pose, orientations, aperture, **options),
            )
        valid &= env_clear >= GRASP_CLEARANCE_M
    path_clear = depths.new_full((len(local),), torch.nan)
    if collision is not None and geometry is not None and "path_start_orn" in state:
        valid, path_clear = filter_depth_paths(
            state,
            valid,
            goals,
            travel_depths,
            axis,
            opening[:, 0, 0],
            collision,
            geometry,
            anchors_checked=anchors_checked,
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
    distance = travel_depths[rows, safe]
    # Wrist tilt changes geometry, never the selected translation direction.
    alignment = goal - distance[:, None] * axis
    return (
        goal,
        alignment,
        {
            "opening_angle_rad": opening[:, 0, 0],
            "depth_samples_m": travel_depths,
            "depth_bilateral_support": bilateral,
            "depth_environment_clearance_m": env_clear,
            "depth_environment_clearance_cap_m": GRASP_CLEARANCE_M + 0.0001,
            "depth_valid": valid,
            "depth_kinematic_admissible": depth_admissible,
            "low_target_feedback_enabled": torch.full(
                (len(local),),
                "low_target_feedback_ground_z" in state,
                device=local.device,
                dtype=torch.bool,
            ),
            "depth_selected_index": selected,
            "depth_search_found": found,
            "depth_minimum_m": travel_depths.amin(-1),
            "depth_maximum_m": travel_depths.amax(-1),
            "insertion_distance_m": distance,
            "object_entry_depth_m": pocket["front_x"] - near + depths[rows, safe],
            "object_axis_extent_m": high[:, 0] - low[:, 0],
            "insertion_path_clearance_m": path_clear,
            "predicted_contact_aperture_rad": angle[:, 0][rows, safe],
            "fixed_contact_ee_position_world_m": touching_goals[rows, safe],
            "lateral_alignment_world_m": alignment,
            "alignment_axial_displacement_m": ((alignment - state["ee_pos"]) * axis).sum(-1),
            "insertion_axis_world": axis,
            "grasp_goal_world_m": goal,
            "grasp_orientation_world_wxyz": q.clone(),
            "object_position_at_insertion_m": state["object_state"][:, :3].clone(),
            "selection_policy": "50_static_depths_lateral_free_deepest_bilateral_support",
        },
    )


def _search_insertion_with_tilt(state, points, mask, *, collision=None, geometry=None):
    """Compare 0-20 degree wrist poses with one fixed translation direction."""
    from gr00t.rl.auto_open.motion_math import _quat_multiply
    from gr00t.rl.pick.grasp_rules import wrist_tilt_bank

    count = len(points)
    delta, tilt = wrist_tilt_bank(points)
    choices = len(tilt)
    owners = torch.arange(count, device=points.device).repeat_interleave(choices)
    candidate = {
        key: value[owners]
        for key, value in state.items()
        if torch.is_tensor(value) and value.ndim and value.shape[0] == count
    }
    fixed_direction = state.get("insertion_axis_world")
    if fixed_direction is None:
        fixed_direction = nominal_insertion_direction(state["ee_orn"])
    candidate["insertion_axis_world"] = fixed_direction[owners]
    candidate["path_start_orn"] = candidate["ee_orn"].clone()
    candidate["ee_orn"] = _quat_multiply(candidate["ee_orn"], delta.repeat(count, 1))
    scene = geometry.select(owners) if geometry is not None else None
    end, start, report = search_insertion_depth(
        candidate, points[owners], mask[owners], collision=collision, geometry=scene
    )
    valid = report["depth_search_found"].reshape(count, choices)
    entries = report["object_entry_depth_m"].reshape(count, choices)
    extents = report["object_axis_extent_m"].reshape(count, choices)
    sufficient = valid & ~((entries < 0.03) & (entries < extents * 0.25))
    # Prefer the straightest pose that provides sufficient object entry.
    # If every pose is too shallow, retain the deepest one for failure diagnostics.
    angles = tilt[None].expand(count, -1)
    smallest = angles.masked_fill(~sufficient, torch.inf).amin(-1)
    eligible = sufficient & (angles == smallest[:, None])
    eligible = torch.where(sufficient.any(-1, keepdim=True), eligible, valid)
    deepest = entries.masked_fill(~eligible, -torch.inf).amax(-1)
    eligible &= entries == deepest[:, None]
    smallest = angles.masked_fill(~eligible, torch.inf).amin(-1)
    eligible &= angles == smallest[:, None]
    index = report["depth_selected_index"].clamp_min(0)
    clearance = report["depth_environment_clearance_m"].gather(1, index[:, None])[:, 0]
    # Restore the original full-distance tie break only for axes still tied
    # on both physical entry and tilt. No dense 50-depth bank needs that range.
    tied = eligible & (eligible.sum(-1, keepdim=True) > 1)
    tied_rows = torch.where(tied.flatten())[0]
    if (
        report.get("depth_environment_clearance_cap_m") is not None
        and collision is not None
        and geometry is not None
        and len(tied_rows)
    ):
        pose = end[tied_rows, None]
        touch = report["fixed_contact_ee_position_world_m"][tied_rows, None]
        rotation = report["grasp_orientation_world_wxyz"][tied_rows, None]
        opening = report["opening_angle_rad"][tied_rows, None]
        contact = report["predicted_contact_aperture_rad"][tied_rows, None]
        exact = entries.new_full((len(tied_rows),), torch.inf)
        tied_scene = scene.select(tied_rows)
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            gap = collision.gripper_pose_clearance(
                tied_scene,
                pose + fraction * (touch - pose),
                rotation,
                opening + fraction * (contact - opening),
                maximum_distance_m=2.0,
            )[:, 0]
            exact = torch.minimum(exact, gap)
        clearance[tied_rows] = exact
    clearance = clearance.reshape(count, choices)
    selected = clearance.masked_fill(~eligible, -torch.inf).argmax(-1)
    source = torch.arange(count, device=points.device) * choices + selected
    diagnostics = {
        key: value[source]
        if torch.is_tensor(value) and value.ndim and value.shape[0] == len(owners)
        else value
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
        minimum_object_entry_depth_m=torch.minimum(
            entry.new_full(entry.shape, 0.03), extent * 0.25
        ),
        axis_tilt_used=tilt[selected] > 0,
        axis_tilt_angle_deg=tilt[selected],
        axis_tilt_candidate_count=torch.full(
            (count,), choices, device=points.device, dtype=torch.long
        ),
        axis_tilt_candidate_valid=valid,
        axis_candidate_entry_depth_m=entries,
        axis_tilt_path_clearance_m=diagnostics["insertion_path_clearance_m"],
        selection_policy="all_65_axes_50_depths_sufficient_entry_minimum_tilt_then_deepest",
    )
    return end[source], start[source], diagnostics


def search_insertion_with_tilt(state, points, mask, *, collision=None, geometry=None):
    """Batch similarly sized point clouds without rescanning padding vertices.

    All original points, 65 axes and 50 depths remain. A handful of GPU banks
    bounds padding work instead of making every object use the largest mesh.
    """
    count, width = mask.shape
    sizes = mask.sum(-1).clamp_min(1)
    end, start = points.new_empty(count, 3), points.new_empty(count, 3)
    diagnostics = {}
    lower, upper = 0, min(512, width)
    while lower < width:
        rows = torch.where((sizes > lower) & (sizes <= upper))[0]
        if len(rows):
            whole = len(rows) == count
            local_mask = mask if whole else mask[rows]
            columns = torch.where(local_mask.any(0))[0]
            if not len(columns):
                columns = torch.zeros(1, device=mask.device, dtype=torch.long)
            local_points = points if whole else points[rows]
            if len(columns) != width:
                local_points, local_mask = local_points[:, columns], local_mask[:, columns]
            local_state = (
                state
                if whole
                else {
                    key: value[rows]
                    if torch.is_tensor(value) and value.ndim and value.shape[0] == count
                    else value
                    for key, value in state.items()
                }
            )
            local_scene = geometry if whole or geometry is None else geometry.select(rows)
            e, s, report = _search_insertion_with_tilt(
                local_state, local_points, local_mask, collision=collision, geometry=local_scene
            )
            end[rows], start[rows] = e, s
            for key, value in report.items():
                if torch.is_tensor(value) and value.ndim and value.shape[0] == len(rows):
                    if key not in diagnostics:
                        diagnostics[key] = value.new_empty((count, *value.shape[1:]))
                    diagnostics[key][rows] = value
                else:
                    diagnostics[key] = value
        lower, upper = upper, min(width, upper * 4)
    return end, start, diagnostics
