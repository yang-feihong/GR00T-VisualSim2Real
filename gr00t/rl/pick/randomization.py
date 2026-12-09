"""Reject invalid support, approach, and visibility combinations before spawning."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.pick.grasp_rules import asset_rule_support, mode_rules, placement_profile
from gr00t.rl.pick.task_config import INITIAL_ARM_NOISE_RAD, MIDDLE_PRESET, initial_middle_joints
from gr00t.rl.scene.scene_geometry import SURFACE_NAMES
from gr00t.rl.pick.semantic_sampling_config import SemanticSamplingConfig, load_sampling_config, NON_FLOOR
from gr00t.rl.pick.semantic_sampling import scene_semantic_catalog
from gr00t.rl.pick.support_features import (
    MIN_FLAT_SUPPORT_WIDTH_M,
    asset_support_features,
    flat_support_probe_mask,
    flat_support_probe_origins,
)
from gr00t.rl.scene.support_surfaces import native_support_rays, support_geometry, support_rays, upward_support
from gr00t.rl.scene.occupancy import NoSafeRobotSpawn, Occupancy


@dataclass(frozen=True)
class PickRandomizationConfig:
    spawn_distance_min_m: float = 1.0
    spawn_distance_max_m: float = 3.2
    max_heading_error_deg: float = 60.0
    edge_setback_max_m: float = 0.16
    support_height_max_m: float = 1.05
    support_flatness_m: float = 0.006
    support_min_width_m: float = MIN_FLAT_SUPPORT_WIDTH_M
    arm_joint_noise_rad: float = INITIAL_ARM_NOISE_RAD
    candidates: int = 1000
    semantic_sampling: SemanticSamplingConfig = field(default_factory=load_sampling_config)
    support_request: str = "any"


def initial_arm_joints(seeds, device, config):
    """One unchanged per-seed pose for spawn prediction and reset serialization."""
    from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
    from gr00t.rl.utils.b2z1_asset import ROBOT_URDF

    limits = torch.tensor(read_arm_joint_limits(ROBOT_URDF).copy(), device=device, dtype=torch.float32)
    return initial_middle_joints(seeds, limits, noise_rad=config.arm_joint_noise_rad)


def _proposal_inputs(record, geometry, config):
    if not hasattr(geometry, "pick_proposal_inputs"):
        geometry.pick_proposal_inputs = {}
    key = (str(record.usd_path), config)
    if key not in geometry.pick_proposal_inputs:
        occupancy = Occupancy(record, geometry.device, config)
        edges = _furniture_edges(geometry, config)
        geometry.pick_proposal_inputs[key] = (
            occupancy, _prefer_approachable_edges(occupancy, geometry, edges, config),
        )
    occupancy, edges = geometry.pick_proposal_inputs[key]
    geometry.pick_sampling_occupancy = occupancy
    return occupancy, edges


def _prefer_approachable_edges(occupancy, geometry, boundary, config):
    """Bias proposals using cached scene checks, retaining every support edge."""
    edges, inward, cdf = boundary
    if not len(edges):
        return boundary
    center = edges.mean(1)
    inset = config.support_min_width_m / 2 * inward.abs().sum(-1) + 0.003
    center[:, :2] += inward * inset[:, None]
    offsets = torch.linspace(-math.pi / 3, math.pi / 3, 7, device=geometry.device)
    angle = torch.atan2(inward[:, 1], inward[:, 0])[:, None] + offsets[None]
    angle = angle[:, :, None].expand(-1, -1, 5).reshape(len(edges), -1)
    forward = torch.stack((angle.cos(), angle.sin()), -1)
    distance = torch.linspace(config.spawn_distance_min_m, config.spawn_distance_max_m, 5,
                              device=geometry.device).repeat(7)
    start = center[:, None, :2] - distance[None, :, None] * forward
    station = center[:, None, :2] - 0.69 * forward
    possible = occupancy.free(start) & occupancy.segment_clear(start, station)
    camera = torch.cat((
        start + 0.46 * forward, start.new_full((*start.shape[:-1], 1), 0.546),
    ), -1)
    target = center[:, None].expand(-1, angle.shape[1], -1).clone()
    target[..., 2] += config.support_min_width_m / 2
    possible &= geometry.visible(camera, target)
    preferred = possible.any(-1)
    if not preferred.any():
        return boundary
    lengths = torch.diff(cdf, prepend=cdf.new_zeros(1))
    broad_mass = lengths / cdf[-1]
    preferred_mass = lengths * preferred
    preferred_mass /= preferred_mass.sum()
    # Half the probability stays on all original edges. Approximate scene
    # checks change sampling density, never become an admission condition.
    return edges, inward, ((broad_mass + preferred_mass) / 2).cumsum(0)


def _furniture_edges(geometry, config):
    """Cache supported boundary segments from native scene surfaces."""
    if not hasattr(geometry, "pick_furniture_edges"):
        geometry.pick_furniture_edges = {}
    if config not in geometry.pick_furniture_edges:
        native = support_geometry(geometry, native_only=hasattr(geometry, "native_face_mask"))
        faces = native.faces.reshape(-1, 3).long()
        z = native.points[faces, 2]
        faces = faces[(z.amin(-1) >= 0.12) & (z.amax(-1) <= config.support_height_max_m)]
        edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        ordered = edges.sort(-1).values
        keys = ordered[:, 0] * len(native.points) + ordered[:, 1]
        _, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
        edges = native.points[edges[counts[inverse] == 1]]
        delta = edges[:, 1, :2] - edges[:, 0, :2]
        lengths = delta.norm(dim=-1)
        edges, delta, lengths = edges[lengths > 1e-6], delta[lengths > 1e-6], lengths[lengths > 1e-6]
        # Filter local boundary segments, never reject a long edge by one midpoint.
        pieces = torch.ceil(lengths / config.support_min_width_m).long().clamp_min(1)
        owner = torch.repeat_interleave(torch.arange(len(edges), device=geometry.device), pieces)
        local = torch.arange(len(owner), device=geometry.device) - torch.repeat_interleave(pieces.cumsum(0)-pieces, pieces)
        fraction = local.to(lengths.dtype) / pieces[owner]
        step = (edges[owner, 1] - edges[owner, 0]) / pieces[owner, None]
        start = edges[owner, 0] + fraction[:, None] * (edges[owner, 1] - edges[owner, 0])
        edges = torch.stack((start, start + step), 1)
        delta = edges[:, 1, :2] - edges[:, 0, :2]
        lengths = delta.norm(dim=-1)
        inward = torch.stack((-delta[:, 1], delta[:, 0]), -1) / lengths[:, None]
        if len(edges):
            anchor = edges.mean(1)
            inset = config.support_min_width_m / 2 * inward.abs().sum(-1) + 0.003
            anchor[:, :2] += inward * inset[:, None]
            origins = anchor.clone()
            origins[:, 2] = 1.35
            probes = flat_support_probe_origins(origins, config.support_min_width_m)
            edge_probe = origins.clone()
            edge_probe[:, :2] -= inward * config.edge_setback_max_m
            queries = torch.cat((origins[:, None], probes, edge_probe[:, None]), 1)
            ends = queries.clone()
            ends[..., 2] = -0.2
            hits, normals, _ = native_support_rays(geometry, queries, ends)
            keep = upward_support(normals[:, 0]) & ((hits[:, 0, 2] - anchor[:, 2]).abs() < config.support_flatness_m)
            keep &= flat_support_probe_mask(hits[:, 1:-1], normals[:, 1:-1], hits[:, 0, 2], flatness_m=config.support_flatness_m)
            keep &= hits[:, -1, 2] < hits[:, 0, 2] - 0.15
            edges, inward, lengths = edges[keep], inward[keep], lengths[keep]
        geometry.pick_furniture_edges[config] = edges, inward, lengths.cumsum(0)
    return geometry.pick_furniture_edges[config]


def sample_candidates_batch(record, assets, geometry, seeds, config=None, *, semantic_requests=None):
    """One proposal and geometry batch per scene; no per-environment device dispatch."""
    from gr00t.rl.robot_control.tensor_random import episode_uniform

    if len(assets) != len(seeds) or not seeds:
        raise ValueError("A candidate batch requires one asset for each seed")
    config = config or PickRandomizationConfig()
    occupancy, regions = _proposal_inputs(record, geometry, config)
    semantic_catalog = scene_semantic_catalog(record, geometry, config)
    seed_tensor = torch.as_tensor(seeds, device=geometry.device, dtype=torch.int64)
    random = episode_uniform(seed_tensor, 0x504C4143, config.candidates, 12)
    sizes = random.new_tensor([asset["size_m"] for asset in assets])[:, None]
    contacts, centers = asset_support_features(assets, geometry)
    rule_points, rule_mask = asset_rule_support(assets, geometry.device)
    identity = sizes.new_tensor([1, 0, 0, 0]).expand(len(assets), -1)
    shape_profiles = placement_profile(
        rule_points,
        rule_mask,
        sizes.new_zeros(len(assets), 3),
        identity,
        sizes.new_zeros(len(assets)),
    )
    target_xy, semantic_region, semantic_category, category_mass = semantic_catalog.sample_targets(
        seed_tensor, random, regions, contacts, config, fixed=semantic_requests, assets=assets)
    from gr00t.rl.pick.room_spawn_sampling import sample_room_starts_batch
    start, start_yaw, heading, room_found = sample_room_starts_batch(
        record, geometry, occupancy, semantic_catalog, target_xy, semantic_region, random, config)
    forward = torch.stack((heading.cos(), heading.sin()), -1)
    radius = 0.60 + random[..., 1] * 0.18
    station = target_xy - radius[..., None] * forward
    proposals = (
        random[..., :8].flatten(0, 1),
        station.flatten(0, 1),
        heading.flatten(),
        forward.flatten(0, 1),
        target_xy.flatten(0, 1),
        sizes.expand(-1, config.candidates, -1).flatten(0, 1),
    )
    result = _evaluate_candidates(
        geometry,
        occupancy,
        proposals,
        config,
        starts=(start.flatten(0, 1), start_yaw.flatten(), room_found.flatten()),
        shape_profiles={
            key: value[:, None].expand(-1, config.candidates, *value.shape[1:]).flatten(0, 1)
            for key, value in shape_profiles.items()
        },
        support_contacts=contacts[:, None].expand(-1, config.candidates, -1, -1).flatten(0, 1),
        non_floor=((semantic_category==NON_FLOOR[0]) | (semantic_category==NON_FLOOR[1]))[:,None].expand(-1,config.candidates).flatten(),
        support_centers=centers[:, None].expand(-1, config.candidates, -1).flatten(0, 1),
    )
    semantic_membership = semantic_catalog.contains(semantic_region,
        result['object_position'][:,:2].reshape(len(seeds),config.candidates,2),
        result['support_z'].reshape(len(seeds),config.candidates))
    compatible = (category_mass.sum(-1) > 0)[:, None].expand(-1, config.candidates)
    result['checks']['object_position_semantics'] = compatible.flatten()
    result['checks']['valid'] &= compatible.flatten()
    result['checks']['semantic_region_membership'] = semantic_membership.flatten()
    result['checks']['valid'] &= semantic_membership.flatten()
    result['semantic_region_index'] = semantic_region.flatten()
    result['semantic_category_index'] = semantic_category[:,None].expand(-1,config.candidates).flatten()
    result['semantic_catalog'] = semantic_catalog
    result['semantic_category_probabilities'] = category_mass
    rows = []
    for index in range(len(seeds)):
        sl = slice(index * config.candidates, (index + 1) * config.candidates)
        rows.append(
            {
                key: (
                    {name: mask[sl] for name, mask in value.items()}
                    if key == "checks"
                    else value[index]
                    if key == "semantic_category_probabilities"
                    else value[sl]
                    if torch.is_tensor(value)
                    else value
                )
                for key, value in result.items()
            }
        )
    return rows


def _approach_spawn_candidates(geometry, occupancy, random, station, heading, forward, target, surface, config, *, starts, non_floor=None):
    """Shared external-target start, heading, corridor and camera predicates."""
    count, device = len(random), geometry.device
    target_xy = target[:, :2]
    support_z = surface[:, 2]
    edge_probe = target.clone()
    edge_probe[:, 2] = 1.35
    edge_probe[:, :2] -= forward * config.edge_setback_max_m
    edge_end = edge_probe.clone()
    edge_end[:, 2] = -0.2
    edge_hit, _, _ = support_rays(geometry, edge_probe, edge_end)
    floor = support_z < 0.12 if non_floor is None else ~non_floor
    near_edge = floor | (edge_hit[:, 2] < support_z - 0.15)
    offsets = target.new_tensor(
        [
            [0, 0],
            [0.10, 0],
            [-0.10, 0],
            [0, 0.10],
            [0, -0.10],
            [0.10, 0.10],
            [-0.10, 0.10],
            [0.10, -0.10],
            [-0.10, -0.10],
        ]
    )
    overhead_from = surface[:, None].expand(-1, len(offsets), -1).clone()
    overhead_from[..., :2] += offsets
    overhead_from[..., 2] += 0.07
    overhead_to = overhead_from.clone()
    overhead_to[..., 2] += 0.25
    overhead_clear = geometry.visible(overhead_from, overhead_to).all(-1)
    start, start_yaw, room_found = starts
    camera = target.new_zeros(count, 3)
    camera[:, :2] = start + 0.46 * torch.stack((start_yaw.cos(), start_yaw.sin()), -1)
    camera[:, 2] = 0.546
    camera_delta = target - camera
    camera_distance = torch.linalg.vector_norm(camera_delta, dim=-1)
    horizontal = torch.linalg.vector_norm(camera_delta[:, :2], dim=-1)
    camera_yaw = torch.atan2(camera_delta[:, 1], camera_delta[:, 0])
    heading_error = torch.atan2((camera_yaw - start_yaw).sin(), (camera_yaw - start_yaw).cos())
    # Narrow calibration's usable image requires more than the user's 60-degree heading bound.
    in_fov = (heading_error.abs() < math.radians(30)) & (
        torch.atan2(camera_delta[:, 2].abs(), horizontal) < math.radians(32)
    )
    safe_corridor = occupancy.segment_clear(start, station)
    robot_floor_from = torch.cat((start, torch.full((count, 1), 0.2, device=device)), -1)
    robot_floor_to = robot_floor_from.clone()
    robot_floor_to[:, 2] = -0.2
    ground, ground_normal, _ = support_rays(geometry, robot_floor_from, robot_floor_to)
    ground_valid = (ground[:, 2].abs() < 0.025) & upward_support(ground_normal)
    visible = geometry.visible(camera, target)
    valid = (
        room_found
        & near_edge
        & overhead_clear
        & occupancy.free(start)
        & occupancy.free(station)
        & safe_corridor
        & ground_valid
        & visible
        & in_fov
        & (heading_error.abs() <= math.radians(config.max_heading_error_deg))
    )
    return {
        "base_xy": start, "base_yaw": start_yaw,
        "station_xy": station, "station_yaw": heading,
        "camera_distance": camera_distance, "heading_error": heading_error,
        "selection_priority": random[:, 7],
        "checks": {
            "same_room_spawn_domain": room_found,
            "near_accessible_edge_or_floor": near_edge,
            "gripper_overhead_volume_clear": overhead_clear,
            "spawn_center_on_free_floor": occupancy.free(start),
            "approach_centerline_clear": safe_corridor,
            "ground_support": ground_valid,
            "unoccluded_body_camera": visible,
            "body_camera_fov": in_fov,
            "valid": valid,
        },
    }


def sample_fixed_approach_batch(record, geometry, seeds, targets, config=PickRandomizationConfig()):
    """Sample external-grasp starts around fixed placement points, without a ghost object."""
    from gr00t.rl.robot_control.tensor_random import episode_uniform

    if len(targets) != len(seeds) or not seeds:
        raise ValueError("A fixed approach batch requires one target for each seed")
    occupancy, _ = _proposal_inputs(record, geometry, config)
    seed_tensor = torch.as_tensor(seeds, device=geometry.device, dtype=torch.int64)
    random = episode_uniform(seed_tensor, 0x504C4143, config.candidates, 12)
    target = random.new_tensor([item["object_position"] for item in targets])
    surface = target.clone()
    surface[:, 2] = random.new_tensor([item["support_z"] for item in targets])
    target = target[:, None].expand(-1, config.candidates, -1).flatten(0, 1)
    surface = surface[:, None].expand(-1, config.candidates, -1).flatten(0, 1)
    catalog = scene_semantic_catalog(record, geometry, config)
    try:
        region = torch.tensor([catalog.id_to_index[item['support_semantic']['region_id']] for item in targets],
                              device=geometry.device)[:, None].expand(-1, config.candidates)
    except KeyError as error:
        raise NoSafeRobotSpawn('Fixed external target needs its maintained room/region binding') from error
    from gr00t.rl.pick.room_spawn_sampling import sample_room_starts_batch
    start, start_yaw, heading, room_found = sample_room_starts_batch(
        record, geometry, occupancy, catalog, target[:, :2].reshape(len(seeds), config.candidates, 2),
        region, random, config)
    forward = torch.stack((heading.cos(), heading.sin()), -1)
    station = target[:, :2].reshape(len(seeds), config.candidates, 2) - (0.60 + random[..., 1] * .18)[..., None] * forward
    result = _approach_spawn_candidates(
        geometry, occupancy, random[..., :8].flatten(0, 1), station.flatten(0, 1),
        heading.flatten(), forward.flatten(0, 1), target, surface, config,
        starts=(start.flatten(0, 1), start_yaw.flatten(), room_found.flatten()),
        non_floor=torch.tensor([item.get("support_semantic", {}).get("category") in ("furniture_on", "windowsill")
            if "support_semantic" in item else item["support_z"] >= .12 for item in targets],
            device=geometry.device)[:,None].expand(-1,config.candidates).flatten(),
    )
    semantic_membership = catalog.contains(region,
        target[:, :2].reshape(len(seeds), config.candidates, 2),
        surface[:, 2].reshape(len(seeds), config.candidates)).flatten()
    result['checks']['semantic_region_membership'] = semantic_membership
    result["checks"]["valid"] &= (torch.isfinite(target).all(-1)
        & torch.isfinite(surface).all(-1) & occupancy.contains(target[:, :2])
        & (surface[:, 2] >= -.02) & (surface[:, 2] <= config.support_height_max_m)
        & semantic_membership)
    rows = []
    for index in range(len(seeds)):
        sl = slice(index * config.candidates, (index + 1) * config.candidates)
        rows.append({key: ({name: mask[sl] for name, mask in value.items()}
                           if key == "checks" else value[sl]) for key, value in result.items()})
    return rows


def _evaluate_candidates(
    geometry,
    occupancy,
    proposals,
    config,
    *,
    starts,
    support_contacts=None,
    support_centers=None,
    shape_profiles=None,
    non_floor=None,
):
    random, station, heading, forward, target_xy, sizes = proposals
    count, device = len(random), geometry.device
    down_from = torch.cat((target_xy, torch.full((count, 1), 1.35, device=device)), -1)
    down_to = down_from.clone()
    down_to[:, 2] = -0.2
    surface, normal, _ = native_support_rays(geometry, down_from, down_to)
    support_z = surface[:, 2]
    support_type = geometry.last_hit_types.clone()
    support_type = torch.where((support_type == 5) & (support_z < 0.12), 0, support_type)
    half_height = sizes[:, 2] / 2
    target = surface.clone()
    target[:, 2] += half_height + 0.003
    if support_contacts is None:
        half_width = sizes[:, :2].amax(-1) / 2 + 0.008
        offsets = target.new_tensor([[1, 0], [-1, 0], [0, 1], [0, -1], [0, 0]])
        offsets = offsets[None] * half_width[:, None, None]
    else:
        yaw = random[:, 4] * (2 * math.pi)
        rotation = torch.stack(((yaw / 2).cos(), yaw * 0, yaw * 0, (yaw / 2).sin()), -1)
        stencil = torch.cat((support_contacts, support_centers[:, None]), 1)
        offsets = _quat_rotate(rotation[:, None], stencil)[..., :2]
    corners = down_from[:, None, :].expand(-1, offsets.shape[1], -1).clone()
    corners[..., :2] += offsets
    contact_count = corners.shape[1]
    width_probes = flat_support_probe_origins(down_from, config.support_min_width_m)
    support_probes = torch.cat((corners, width_probes), 1)
    ends = support_probes.clone()
    ends[..., 2] = -0.2
    probe_hits, probe_normals, _ = native_support_rays(geometry, support_probes, ends)
    corner_hits, corner_normals = probe_hits[:, :contact_count], probe_normals[:, :contact_count]
    wide_support = flat_support_probe_mask(
        probe_hits[:, contact_count:], probe_normals[:, contact_count:], support_z,
        flatness_m=config.support_flatness_m,
    )
    hit_supported = (corner_hits[..., 2] - support_z[:, None]).abs() < config.support_flatness_m
    hit_supported &= upward_support(corner_normals)
    # Raw-mesh bottom-band vertices are support probes, not the cooked PhysX
    # contact manifold. Do not infer static balance from their convex hull:
    # reviewed resting poses may settle slightly before acquiring support.
    # Keep geometric support evidence; actual settling and support identity
    # remain mandatory in task_initialization's physical admission.
    supported = (
        hit_supported.all(-1)
        if support_contacts is None
        else hit_supported[:, :-1].any(-1) & hit_supported[:, -1]
    )
    support = (
        upward_support(normal)
        & (support_z >= -0.02)
        & (support_z <= config.support_height_max_m)
        & supported
        & wide_support
    )
    in_map = occupancy.contains(support_probes[..., :2]).all(-1)
    support &= in_map
    approach = _approach_spawn_candidates(
        geometry, occupancy, random, station, heading, forward, target, surface, config, starts=starts, non_floor=non_floor
    )
    near_edge = approach["checks"]["near_accessible_edge_or_floor"]
    valid = support & approach["checks"]["valid"]
    top_height = target[:, 2] + half_height
    rules = mode_rules(sizes[:, 2], top_height)
    if shape_profiles is None:
        footprint_long = sizes[:, :2].amax(-1)
        footprint_short = sizes[:, :2].amin(-1)
        sensitive = footprint_long / footprint_short.clamp_min(1e-8) >= 2
    else:
        footprint_long = shape_profiles["top_long_m"]
        footprint_short = shape_profiles["top_short_m"]
        sensitive = shape_profiles["direction_sensitive"]
    valid &= rules["mode_available"]
    checks = {
        "grasp_mode_available": rules["mode_available"],
        "furniture_surface": support_z >= 0.12,
        "furniture_support": support & (support_z >= 0.12),
        "accessible_furniture_edge": support & near_edge & (support_z >= 0.12),
        "flat_supported": support,
        "object_within_map": in_map,
        "flat_support_width_at_least_5cm": wide_support,
        **approach["checks"],
        "valid": valid,
    }
    return {
        "grasp_direction_sensitive": sensitive,
        "grasp_side_allowed": rules["side_allowed"],
        "grasp_top_allowed": rules["top_allowed"],
        "grasp_preferred_mode": rules["preferred_mode"],
        "grasp_top_height_m": top_height,
        "grasp_object_height_m": sizes[:, 2],
        "grasp_footprint_long_m": footprint_long,
        "grasp_footprint_short_m": footprint_short,
        "object_position": target,
        "object_yaw": random[:, 4] * 2 * math.pi,
        "support_z": support_z,
        "support_type": support_type,
        **{key: value for key, value in approach.items() if key != "checks"},
        "checks": checks,
        "occupancy": occupancy,
        "selection_priority": random[:, 7],
    }


def select_and_serialize_batch(candidates, record, assets, seeds, supports, config):
    """GPU support/point selection; transfer only final descriptors and diagnostics."""
    from gr00t.rl.robot_control.tensor_metadata import to_host

    valid = torch.stack([row["checks"]["valid"] for row in candidates])
    kinds = torch.stack([row["support_type"] for row in candidates])
    heights = torch.stack([row["support_z"] for row in candidates])
    requested = kinds.new_tensor(
        [
            -1
            if support == "any"
            else -2
            if support == "furniture"
            else -3
            if support == "floor"
            else -1 if support in ("furniture_on","furniture_beside","windowsill","wall_beside","wall_corner","door_beside") else SURFACE_NAMES.index(support)
            for support in supports
        ]
    )
    valid &= torch.where(
        requested[:,None] == -1, torch.ones_like(valid),
        torch.where(requested[:, None] == -2,
        heights >= 0.12,
        torch.where(requested[:, None] == -3, heights < 0.12, kinds == requested[:, None])),
    )
    priority = torch.stack([row["selection_priority"] for row in candidates])
    from gr00t.rl.robot_control.initialization_sampling import select_pose_candidates
    selected, _ = select_pose_candidates(valid, priority)
    rows = torch.arange(len(candidates), device=valid.device)
    checks = {
        key: torch.stack([row["checks"][key] for row in candidates])
        for key in candidates[0]["checks"]
    }
    checks["supported_grasp_surface"] = torch.ones_like(valid)
    checks["requested_support"] = valid
    fields = (
        "object_position",
        "object_yaw",
        "support_z",
        "support_type",
        "base_xy",
        "base_yaw",
        "station_xy",
        "station_yaw",
        "camera_distance",
        "heading_error",
        "grasp_direction_sensitive",
        "grasp_side_allowed",
        "grasp_top_allowed",
        "grasp_preferred_mode",
        "grasp_top_height_m",
        "grasp_object_height_m",
        "grasp_footprint_long_m",
        "grasp_footprint_short_m",
    )
    semantic = all('semantic_region_index' in row for row in candidates)
    if semantic:
        fields += ('semantic_region_index','semantic_category_index')
    host = to_host(
        {
            "valid": valid.any(-1),
            "index": selected,
            "fields": {
                key: torch.stack([row[key] for row in candidates])[rows, selected] for key in fields
            },
            "checks": {key: value[rows, selected] for key, value in checks.items()},
            "counts": {key: value.sum(-1) for key, value in checks.items()},
            "initial_arm_joints": initial_arm_joints(seeds, valid.device, config),
            "semantic_category_probabilities": (torch.stack([row["semantic_category_probabilities"] for row in candidates]) if semantic else torch.empty(0,device=valid.device)),
        }
    )
    episodes = []
    for row, (asset, seed) in enumerate(zip(assets, seeds, strict=True)):
        if semantic:
            candidates[row]['sampled_semantic'] = candidates[row]['semantic_catalog'].descriptor(
                host['fields']['semantic_region_index'][row], host['semantic_category_probabilities'][row])
        if not host["valid"][row]:
            episodes.append(None)
            continue
        values = {key: value[row] for key, value in host["fields"].items()}
        episodes.append(
            {
                "grasp_rules": {
                    "direction_sensitive": values["grasp_direction_sensitive"],
                    "side_allowed": values["grasp_side_allowed"],
                    "top_allowed": values["grasp_top_allowed"],
                    "preferred_mode": "top" if values["grasp_preferred_mode"] == 0 else "side",
                    "object_top_above_ground_m": values["grasp_top_height_m"],
                    "object_height_m": values["grasp_object_height_m"],
                    "top_long_m": values["grasp_footprint_long_m"],
                    "top_short_m": values["grasp_footprint_short_m"],
                    "direction_ratio_threshold": 2.0,
                },
                "seed": seed,
                "scene_id": record.scene_id,
                "scene_usd_path": str(record.usd_path),
                "asset": asset,
                "object_position": values["object_position"],
                "object_yaw": values["object_yaw"],
                "support_z": values["support_z"],
                "support_kind": "floor" if values["support_z"] < 0.12 else "furniture",
                "support_type": SURFACE_NAMES[values["support_type"]],
                "base_xy": values["base_xy"],
                "base_yaw": values["base_yaw"],
                "station_xy": values["station_xy"],
                "station_yaw": values["station_yaw"],
                "camera_distance_m": values["camera_distance"],
                "heading_error_rad": values["heading_error"],
                "checks": {key: value[row] for key, value in host["checks"].items()},
                "candidate_counts": {key: value[row] for key, value in host["counts"].items()},
                "candidate_index": host["index"][row],
                "arm_preset": list(MIDDLE_PRESET),
                "arm_joint_noise_rad": config.arm_joint_noise_rad,
                "initial_arm_joints": host["initial_arm_joints"][row],
            }
        )
        if semantic:
            episodes[-1]['support_kind'] = 'furniture' if values['semantic_category_index'] in NON_FLOOR else 'floor'
            episodes[-1]['support_semantic'] = candidates[row]['sampled_semantic']
            from gr00t.rl.pick.object_position_semantics import object_position_rule, position_rules
            episodes[-1]['support_semantic'].update(object_position_rule=object_position_rule(asset),
                object_position_rule_version=position_rules()['version'])
            episodes[-1]['support_sampling_config'] = config.semantic_sampling.serialize()
            episodes[-1]['support_request'] = config.support_request
    return episodes, host["counts"]
