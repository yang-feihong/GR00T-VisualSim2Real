"""GPU shape features, support reductions, and batched placement-surface probes."""

import torch

from gr00t.rl.scene.support_surfaces import upward_support


MIN_FLAT_SUPPORT_WIDTH_M = 0.05


def flat_support_probe_origins(origins, minimum_width_m=MIN_FLAT_SUPPORT_WIDTH_M):
    """Probe a 5cm square around each proposed placement, including its interior."""
    offsets = torch.linspace(-0.5, 0.5, 9, device=origins.device, dtype=origins.dtype)
    x, y = torch.meshgrid(offsets, offsets, indexing="ij")
    xy = torch.stack((x.flatten(), y.flatten()), -1) * minimum_width_m
    probes = origins[..., None, :].expand(*origins.shape[:-1], len(xy), 3).clone()
    probes[..., :2] += xy
    return probes


def flat_support_probe_mask(hits, normals, surface_z, *, flatness_m=0.006):
    """Sampling condition only; retain the existing flatness and normal limits."""
    return (((hits[..., 2] - surface_z[..., None]).abs() < flatness_m)
            & upward_support(normals)).all(-1)


def asset_support_features(assets, geometry, *, contact_band_m=0.002):
    """Load immutable hulls once, then reduce all missing shapes in one GPU batch."""
    from pathlib import Path

    import numpy as np

    if not hasattr(geometry, "pick_asset_support_cache"):
        geometry.pick_asset_support_cache = {}
    cache = geometry.pick_asset_support_cache
    keys = [(asset.get("usd_path", ("box", *asset["size_m"])), contact_band_m) for asset in assets]
    missing = dict(zip(keys, assets))
    missing = {key: value for key, value in missing.items() if key not in cache}
    if missing:
        vertices, faces, counts, face_counts, genuine = [], [], [], [], []
        offset = 0
        for asset in missing.values():
            if "usd_path" in asset:
                directory = Path(asset["usd_path"]).parent
                points = np.load(directory / "collision_support.npy")
                triangles = np.load(directory / "collision_faces.npy")
                genuine.append(True)
            else:
                points = np.asarray(
                    [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)],
                    dtype=np.float32,
                ) * np.asarray(asset["size_m"], dtype=np.float32)
                triangles = np.empty((0, 3), dtype=np.int64)
                genuine.append(False)
            vertices.append(points)
            faces.append(triangles + offset)
            counts.append(len(points))
            face_counts.append(len(triangles))
            offset += len(points)
        device = geometry.device
        points = torch.as_tensor(np.concatenate(vertices), device=device, dtype=torch.float32)
        triangles = torch.as_tensor(np.concatenate(faces), device=device, dtype=torch.long)
        rows = torch.arange(len(missing), device=device)
        owner = rows.repeat_interleave(torch.tensor(counts, device=device))
        bottom = points.new_full((len(missing),), torch.inf)
        bottom.scatter_reduce_(0, owner, points[:, 2], reduce="amin")
        directions = points.new_tensor(
            [
                [1, 0],
                [1, 1],
                [0, 1],
                [-1, 1],
                [-1, 0],
                [-1, -1],
                [0, -1],
                [1, -1],
            ]
        )
        score = points[:, :2] @ directions.T
        score = score.masked_fill(
            (points[:, 2] > bottom[owner] + contact_band_m)[:, None], -torch.inf
        )
        maxima = points.new_full((len(missing), 8), -torch.inf)
        owners = owner[:, None].expand(-1, 8)
        maxima.scatter_reduce_(0, owners, score, reduce="amax")
        indices = torch.arange(len(points), device=device)[:, None].expand(-1, 8)
        indices = indices.masked_fill(score != maxima[owner], len(points))
        selected = torch.full((len(missing), 8), len(points), device=device, dtype=torch.long)
        selected.scatter_reduce_(0, owners, indices, reduce="amin")
        contacts = points[selected]
        centers = points.new_zeros(len(missing), 3)
        if len(triangles):
            corners = points[triangles].double()
            a, b, c = corners.unbind(1)
            volume = (a * torch.cross(b, c, dim=-1)).sum(-1)
            triangle_owner = rows.repeat_interleave(torch.tensor(face_counts, device=device))
            total = volume.new_zeros(len(missing)).scatter_add_(0, triangle_owner, volume)
            numerator = volume.new_zeros(len(missing), 3)
            numerator.scatter_add_(
                0, triangle_owner[:, None].expand(-1, 3), volume[:, None] * (a + b + c)
            )
            real = torch.tensor(genuine, device=device)
            torch._assert_async(((total.abs() > 1e-12) | ~real).all(), "Closed hull needed for COM")
            denominator = torch.where(real, total * 4, torch.ones_like(total))
            centers = (numerator / denominator[:, None]).float()
        for index, key in enumerate(missing):
            cache[key] = (contacts[index], centers[index])
    return torch.stack([cache[key][0] for key in keys]), torch.stack(
        [cache[key][1] for key in keys]
    )


def supported_contact_margin(points, supported, center):
    """Minimum COM distance to the convex support polygon, in metres on device."""
    start = points[:, :, None, :2]
    edge = points[:, None, :, :2] - start
    delta = points[:, None, None, :, :2] - start[..., None, :]
    cross = edge[..., 0, None] * delta[..., 1] - edge[..., 1, None] * delta[..., 0]
    length = edge.norm(dim=-1)
    boundary = ((cross >= -1e-9) | ~supported[:, None, None]).all(-1)
    boundary &= supported[:, :, None] & supported[:, None, :] & (length > 1e-7)
    to_center = center[:, None, None, :2] - start
    distance = edge[..., 0] * to_center[..., 1] - edge[..., 1] * to_center[..., 0]
    distance /= length.clamp_min(1e-7)
    margin = distance.masked_fill(~boundary, torch.inf).amin((-2, -1))
    return torch.where(boundary.any((-2, -1)), margin, torch.full_like(margin, -torch.inf))
