"""Rule-constrained grasp targets and reachability-aware staging trajectories."""

import torch

from gr00t.rl.robot_control.precision import planning_precision
from gr00t.rl.data_collection.planning import recording_subset

from gr00t.rl.pick.grasp_rules import grasp_orientation, placement_profile
from gr00t.rl.pick.pregrasp_search import search_pregrasp, CANDIDATE_COUNT, ORIENTATION_CHOICES

PREGRASP_BATCH_SIZE = 32
# Bound the expanded double-precision hull workspace, without dropping points,
# orientations or placements. Side endpoint previews can expand all placements.
PREGRASP_POINT_BUDGET = 6_000_000


@planning_precision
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
    target_geometry=None,
    force_top_down=False,
    pregrasp_standoff_m=0.08,
):
    """Generate the pregrasp path; preview insertion geometry for endpoint centering."""
    expansion = ORIENTATION_CHOICES if force_top_down else CANDIDATE_COUNT
    # Padding is not geometry. Pack contiguous rows using their last valid
    # support point, so one detailed mesh cannot inflate every other object.
    last = torch.where(mask, torch.arange(1, points.shape[1]+1, device=mask.device), 0).amax(-1)
    lengths = last.clamp_min(1).cpu().tolist()
    groups = []
    begin, width = 0, 0
    for row, length in enumerate(lengths):
        proposed = max(width, length)
        if row > begin and (row-begin >= PREGRASP_BATCH_SIZE or
                            (row-begin+1)*proposed*expansion > PREGRASP_POINT_BUDGET):
            groups.append((begin, row, width)); begin, width = row, 0
        width = max(width, length)
    groups.append((begin, len(points), width))
    if len(groups) > 1:
        paths, reports = [], []
        for begin, end, width in groups:
            rows = torch.arange(begin, end, device=points.device)
            select = lambda view: view.select(rows) if hasattr(view, 'select') else view
            with recording_subset(rows):
                path, report = plan_rule_grasp(
                    {key: value[rows] for key, value in state.items()},
                    points[rows, :width], mask[rows, :width], ground_z[rows], limits, collision, select(geometry), dt,
                    capacity=capacity, transit_geometry=select(transit_geometry),
                    target_geometry=select(target_geometry), force_top_down=force_top_down,
                    pregrasp_standoff_m=pregrasp_standoff_m,
                )
            paths.append(path); reports.append(report)
        merged = {}
        for key in dict.fromkeys(key for report in reports for key in report):
            values = [report.get(key, 0) if key.endswith('iterations') else report[key]
                      for report in reports]
            if torch.is_tensor(values[0]) and values[0].ndim:
                merged[key] = torch.cat(values)
            elif key.endswith('iterations'):
                merged[key] = max(values)
            else:
                merged[key] = values[0]
        return tuple(torch.cat(values) for values in zip(*paths)), merged
    points, mask = points[:, :width], mask[:, :width]
    profile = placement_profile(
        points,
        mask,
        state["object_state"][:, :3],
        state["object_state"][:, 3:7],
        ground_z,
        prefer_planar_capture=True,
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
        state,
        points,
        mask,
        q,
        pregrasp_standoff_m,
        collision,
        basket=getattr(geometry, "basket_model", None) if force_top_down else None,
    )
    # Pregrasp is a staging pose, not the final low capture pose. Keep ground
    # top-grasps above the standing policy's low-height saturation; insertion
    # will compute and execute the remaining axial travel after arrival.
    extra_standoff = torch.where(
        profile["top_allowed"], (ground_z + 0.30 - pregrasp[:, 2]).clamp_min(0), 0
    )
    from gr00t.rl.pick.reference_placement import target_volume_centers, center_reference_position
    pregrasp[:, 2] = torch.maximum(pregrasp[:, 2], ground_z + .30)
    pregrasp, reference_shift = center_reference_position(
        pregrasp, q, target_volume_centers(points, mask, state['object_state']))
    start_detail['lateral_placement_world_m'] = pregrasp
    start_detail['reference_centering_shift_world_m'] = reference_shift
    transit_scene = geometry if transit_geometry is None else transit_geometry

    path, searched = search_pregrasp(
        state,
        points,
        mask,
        ground_z,
        q,
        profile,
        limits,
        collision,
        transit_scene,
        dt,
        capacity=capacity,
        standoff=pregrasp_standoff_m,
        basket=force_top_down,
        target_geometry=target_geometry,
    )
    return path, {
        **profile,
        **{f"nominal_{k}": v for k, v in start_detail.items()},
        **angles,
        **searched,
        "pregrasp_tip_standoff_m": pregrasp_standoff_m + extra_standoff,
        "selected_mode": angles["mode"],
    }
