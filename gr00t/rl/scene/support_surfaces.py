"""Shared upward support queries, separate from collision and visibility queries."""

import torch

MIN_SUPPORT_NORMAL_Z = 0.97
SUPPORT_FACE_CHUNK_SIZE = 10_000


def upward_support(normals):
    return torch.isfinite(normals).all(-1) & (normals[..., 2] > MIN_SUPPORT_NORMAL_Z)


def _upward_face_mask(points, faces, native_face_mask=None):
    """Bound temporary vertex/normal storage independently of room triangle count."""
    keep = torch.empty(len(faces), device=faces.device, dtype=torch.bool)
    for start in range(0, len(faces), SUPPORT_FACE_CHUNK_SIZE):
        end = min(start + SUPPORT_FACE_CHUNK_SIZE, len(faces))
        chunk = faces[start:end]
        a = points[chunk[:, 0].long()]
        normals = torch.cross(
            points[chunk[:, 1].long()] - a,
            points[chunk[:, 2].long()] - a,
            dim=-1,
        )
        lengths = normals.norm(dim=-1)
        valid = torch.isfinite(normals).all(-1) & (lengths > 0)
        valid &= normals[:, 2] > MIN_SUPPORT_NORMAL_Z * lengths
        if native_face_mask is not None:
            valid &= native_face_mask[start:end]
        keep[start:end] = valid
    return keep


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
    from gr00t.rl.scene.scene_geometry import SceneGeometry

    faces = geometry.faces.reshape(-1, 3)
    keep = _upward_face_mask(
        geometry.points, faces, geometry.native_face_mask if native_only else None,
    )
    selected = faces[keep]
    labels = None if geometry.labels is None else geometry.labels[keep]
    ids = geometry.support_ids[keep]
    del keep
    if not len(selected):
        # Warp accepts a degenerate sentinel; it can never provide a ray hit.
        selected = faces.new_zeros((1, 3))
        labels = faces.new_full((1,), 5)
        ids = faces.new_full((1,), -1)
    cached = SceneGeometry(geometry.points, selected, device=geometry.device, labels=labels)
    cached.support_ids = ids
    setattr(geometry, cache_name, cached)
    return cached
