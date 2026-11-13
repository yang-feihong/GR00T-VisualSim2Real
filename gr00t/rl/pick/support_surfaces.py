"""Upward support queries, separate from two-sided collision and visibility queries."""

import torch

MIN_SUPPORT_NORMAL_Z = 0.97


def upward_support(normals):
    return torch.isfinite(normals).all(-1) & (normals[..., 2] > MIN_SUPPORT_NORMAL_Z)


def same_support_instance(actual_ids, expected_ids, actual_labels, expected_labels,
                          actual_hits, expected_hits, actual_normals, expected_normals):
    """Preserve furniture identity while treating overlapping floors as one support."""
    from gr00t.rl.pick.admission_policy import SUPPORT_TOLERANCE_M

    actual_labels = torch.where(
        (actual_labels == 5) & (actual_hits[..., 2] < 0.12), 0, actual_labels
    )
    expected_labels = torch.where(
        (expected_labels == 5) & (expected_hits[..., 2] < 0.12), 0, expected_labels
    )
    same_floor = ((actual_labels == 0) & (expected_labels == 0)
                  & ((actual_hits[..., 2] - expected_hits[..., 2]).abs() < SUPPORT_TOLERANCE_M))
    return (
        ((actual_ids == expected_ids) | same_floor)
        & (actual_ids >= 0) & (expected_ids >= 0)
        & upward_support(actual_normals) & upward_support(expected_normals)
    )


def support_rays(geometry, origins, targets):
    """Find the first upward flat surface, ignoring undersides along the ray."""
    query = getattr(geometry, "support_rays", geometry.rays)
    return query(origins, targets)


def native_support_rays(geometry, origins, targets):
    """Placement support must come from the room, never an auxiliary plane."""
    if not hasattr(geometry, "native_face_mask"):
        return support_rays(geometry, origins, targets)
    native = support_geometry(geometry, native_only=True)
    result = native.rays(origins, targets)
    geometry.last_hit_types = native.last_hit_types
    geometry.last_hit_support_ids = native.last_hit_support_ids
    return result


def composite_support_rays(geometry, origins, targets):
    first, *others = geometry.components
    hit, normal, distance = support_rays(first, origins, targets)
    labels, ids = first.last_hit_types.clone(), first.last_hit_support_ids.clone()
    for part in others:
        other, other_normal, other_distance = support_rays(part, origins, targets)
        closer = other_distance < distance
        hit = torch.where(closer[..., None], other, hit)
        normal = torch.where(closer[..., None], other_normal, normal)
        distance = torch.minimum(distance, other_distance)
        labels = torch.where(closer, part.last_hit_types, labels)
        ids = torch.where(closer, part.last_hit_support_ids, ids)
    geometry.last_hit_types, geometry.last_hit_support_ids = labels, ids
    return hit, normal, distance


def support_geometry(geometry, *, native_only=False):
    """Cache one support-only BVH per immutable mesh; preserve face labels/IDs."""
    cache_name = "_native_support_geometry" if native_only else "_support_surface_geometry"
    cached = getattr(geometry, cache_name, None)
    if cached is not None:
        return cached
    from gr00t.rl.pick.scene_geometry import SceneGeometry

    faces = geometry.faces.reshape(-1, 3)
    # Avoid materializing every triangle's three vertices at once for large rooms.
    a = geometry.points[faces[:, 0].long()]
    normals = torch.cross(
        geometry.points[faces[:, 1].long()] - a,
        geometry.points[faces[:, 2].long()] - a,
        dim=-1,
    )
    lengths = normals.norm(dim=-1)
    keep = torch.isfinite(normals).all(-1) & (lengths > 0)
    keep &= normals[:, 2] > MIN_SUPPORT_NORMAL_Z * lengths
    if native_only:
        keep &= geometry.native_face_mask
    selected = faces[keep]
    labels = None if geometry.labels is None else geometry.labels[keep]
    ids = geometry.support_ids[keep]
    if not len(selected):
        # Warp accepts a degenerate sentinel; it can never provide a ray hit.
        selected = faces.new_zeros((1, 3))
        labels = faces.new_full((1,), 5)
        ids = faces.new_full((1,), -1)
    cached = SceneGeometry(geometry.points, selected, device=geometry.device, labels=labels)
    cached.support_ids = ids
    setattr(geometry, cache_name, cached)
    return cached
