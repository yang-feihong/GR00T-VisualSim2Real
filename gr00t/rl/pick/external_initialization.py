"""External scene admission predicates on padded, scene-owned GPU object states."""

import torch

from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.pick.admission_policy import SUPPORT_TOLERANCE_M
from gr00t.rl.pick.distractors import object_category
from gr00t.rl.pick.grasp_rules import asset_rule_support, placement_profile
from gr00t.rl.pick.scene_geometry import SURFACE_NAMES
from gr00t.rl.pick.support_surfaces import support_rays, upward_support


class ExternalAdmissionInputs:
    """Upload descriptor metadata once per proposal, not once per spatial query."""

    def __init__(self, episodes, origins, slots):
        descriptors = [[episode, *episode.get("distractors", [])] for episode in episodes]
        if len(episodes) != len(origins) or any(len(row) > slots for row in descriptors):
            raise ValueError("External admission metadata must match the scene and object slots")
        assets = [
            item["asset"]
            for row in descriptors
            for item in row + [{"asset": {"size_m": [0, 0, 0]}}] * (slots - len(row))
        ]
        points, point_mask = asset_rule_support(assets, origins.device)
        self.support_points = points.reshape(len(episodes), slots, -1, 3)
        self.support_point_mask = point_mask.reshape(len(episodes), slots, -1)
        self.target_support = self.support_points[:, 0]
        self.target_support_mask = self.support_point_mask[:, 0]
        self.ground_z = origins[:, 2]
        self.counts = [len(row) for row in descriptors]
        categories = sorted({object_category(item["asset"]) for row in descriptors for item in row})
        category_ids = {name: index for index, name in enumerate(categories)}
        support, category, positions, active = [], [], [], []
        for row in descriptors:
            support.append(
                [SURFACE_NAMES.index(item["support_type"]) for item in row]
                + [-1] * (slots - len(row))
            )
            category.append(
                [category_ids[object_category(item["asset"])] for item in row]
                + [-1] * (slots - len(row))
            )
            positions.append(
                [item["object_position"] for item in row] + [[0, 0, 0]] * (slots - len(row))
            )
            active.append([True] * len(row) + [False] * (slots - len(row)))
        self.expected_support = torch.tensor(support, device=origins.device, dtype=torch.long)
        self.category_ids = torch.tensor(category, device=origins.device, dtype=torch.long)
        self.mask = torch.tensor(active, device=origins.device, dtype=torch.bool)
        # Match descriptor/world conversion before narrowing to the simulator dtype.
        self.initial_positions = (
            torch.tensor(positions, device=origins.device, dtype=torch.float64)
            + origins[:, None].double()
        ).to(origins.dtype)


def scene_object_checks_batch(state, geometry, metadata):
    """Check actual support; retain scene composition and speed as diagnostics."""
    poses = torch.cat((state["object_state"][:, None], state["distractor_states"]), 1)
    if poses.shape[:2] != metadata.mask.shape:
        raise ValueError("External object states must match the padded admission metadata")
    active = metadata.mask
    positions = torch.where(active[..., None], poses[..., :3], state["root_states"][:, None, :3])
    ends = positions.clone()
    ends[..., 2] = -0.20
    # Resolve the intended support from the sampled position, not the settled pose.
    sampled = torch.where(active[..., None], metadata.initial_positions, positions)
    sampled_ends = sampled.clone()
    sampled_ends[..., 2] = -0.20
    all_hits, all_normals, _ = support_rays(
        geometry,
        torch.cat((positions, sampled), 1), torch.cat((ends, sampled_ends), 1)
    )
    slots = positions.shape[1]
    hits = all_hits[:, :slots]
    labels = geometry.last_hit_types[:, :slots].long()
    actual_support_ids = geometry.last_hit_support_ids[:, :slots]
    expected_support_ids = geometry.last_hit_support_ids[:, slots:]
    sampled_hits = all_hits[:, slots:]
    actual_upward = upward_support(all_normals[:, :slots])
    sampled_upward = upward_support(all_normals[:, slots:])
    sampled_labels = geometry.last_hit_types[:, slots:].long()
    sampled_labels = torch.where(
        (sampled_labels == 5) & (sampled_hits[..., 2] < 0.12), 0, sampled_labels
    )
    actual_labels = torch.where((labels == 5) & (hits[..., 2] < 0.12), 0, labels)
    # Imported floors and /World/ground can overlap. They represent the same
    # floor level, while furniture instances must still match exactly.
    same_floor_level = (
        (actual_labels == 0) & (sampled_labels == 0)
        & ((hits[..., 2] - sampled_hits[..., 2]).abs() < SUPPORT_TOLERANCE_M)
    )
    same_support = ((actual_support_ids == expected_support_ids) | same_floor_level) & (expected_support_ids >= 0)
    same_support &= actual_upward & sampled_upward
    labels = torch.where((labels == 5) & (hits[..., 2] < 0.12), 0, labels)
    pairs = metadata.category_ids * len(SURFACE_NAMES) + labels
    duplicated = (
        (pairs[..., :, None] == pairs[..., None, :]) & active[..., :, None] & active[..., None, :]
    )
    duplicated &= ~torch.eye(poses.shape[1], device=poses.device, dtype=torch.bool)[None]
    points = torch.where(metadata.support_point_mask[..., None], metadata.support_points, 0)
    world = _quat_rotate(poses[..., None, 3:7], points) + positions[..., None, :]
    bottom = world[..., 2].masked_fill(~metadata.support_point_mask, torch.inf).amin(-1)
    error = bottom - hits[..., 2]
    speed = poses[..., 7:10].norm(dim=-1)
    angular_speed = poses[..., 10:13].norm(dim=-1)
    stable = (speed < 0.03) & (angular_speed < 0.15)
    profile = placement_profile(
        metadata.target_support,
        metadata.target_support_mask,
        state["object_state"][:, :3],
        state["object_state"][:, 3:7],
        metadata.ground_z,
    )
    return {
        "original_support_instance_preserved": (same_support | ~active).all(-1),
        "target_grasp_mode_available": profile["mode_available"],
        "object_support_labels_match": ((labels == metadata.expected_support) | ~active).all(-1),
        "all_objects_supported": (((error.abs() < SUPPORT_TOLERANCE_M) & actual_upward) | ~active).all(-1),
    }, {
        **{"grasp_rule." + key: value for key, value in profile.items()},
        "object_category_support_pairs_unique": ~duplicated.any(dim=(-1, -2)),
        "all_objects_stable": (stable | ~active).all(-1),
        "expected_support_instance_ids": expected_support_ids.masked_fill(~active, -1),
        "actual_support_instance_ids": actual_support_ids.masked_fill(~active, -1),
        "actual_support_type_ids": labels.masked_fill(~active, -1),
        "actual_support_height_m": hits[..., 2].masked_fill(~active, torch.nan),
        "sampled_support_height_m": sampled_hits[..., 2].masked_fill(~active, torch.nan),
        "actual_support_normals_world": all_normals[:, :slots].masked_fill(
            ~active[..., None], torch.nan
        ),
        "sampled_support_normals_world": all_normals[:, slots:].masked_fill(
            ~active[..., None], torch.nan
        ),
        "object_support_error_m": error.masked_fill(~active, torch.nan),
        "all_object_speeds_m_s": speed.masked_fill(~active, torch.nan),
        "all_object_angular_speeds_rad_s": angular_speed.masked_fill(~active, torch.nan),
        "distractor_states": state["distractor_states"],
    }
