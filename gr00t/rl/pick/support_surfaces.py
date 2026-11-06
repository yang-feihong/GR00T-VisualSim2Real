"""Upward support queries, separate from two-sided collision and visibility queries."""

import torch


MIN_SUPPORT_NORMAL_Z = 0.97


def upward_support(normals):
    return torch.isfinite(normals).all(-1) & (normals[..., 2] > MIN_SUPPORT_NORMAL_Z)


def support_rays(geometry, origins, targets):
    """Find the first upward flat surface, ignoring undersides along the ray."""
    query = getattr(geometry, "support_rays", geometry.rays)
    return query(origins, targets)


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


def support_geometry(geometry):
    """Cache one support-only BVH per immutable mesh; preserve face labels/IDs."""
    cached = getattr(geometry, "_support_surface_geometry", None)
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
    geometry._support_surface_geometry = cached
    return cached
