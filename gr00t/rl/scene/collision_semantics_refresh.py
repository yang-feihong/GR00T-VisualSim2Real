"""Reprobe physical support while retaining the authored semantic labels.

Room/anchor definitions come from the maintained semantic assets. Their visible
geometry was checked unchanged by the collision publisher. Every support cell
is tested again against the new colliders with the original 9x9/6mm rule.
Existing semantic regions retain only cells with the same physical asset owner;
their heights, masks, polygons and fingerprints are refreshed together.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np
import scipy.ndimage as ndi
import warp as wp

from .collision_asset_publication import file_sha256, write_json_atomic, PUBLICATION_RECIPE_VERSION


@wp.kernel
def _support_heights(mesh: wp.uint64, width: int, x0: float, y0: float, step: float,
                     height: wp.array(dtype=float), face: wp.array(dtype=int)):
    i = wp.tid()
    origin = wp.vec3(x0 + float(i % width) * step, y0 + float(i // width) * step, 1.35)
    query = wp.mesh_query_ray(mesh, origin, wp.vec3(0., 0., -1.), 1.55)
    height[i] = -100.
    face[i] = -1
    if query.result:
        if query.normal[2] > .97:
            height[i] = 1.35 - query.t
            face[i] = query.face


def tree_hashes(root):
    return {str(p.relative_to(root)): file_sha256(p)
            for p in sorted(Path(root).rglob("*")) if p.is_file() and "derived" not in p.relative_to(root).parts}


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _mask_polygon(mask, x0, y0, step):
    """Union horizontal runs, preserving the existing cell-centred convention."""
    import shapely
    boxes = []
    for y, row in enumerate(mask):
        transitions = np.diff(np.r_[False, row, False].astype(np.int8))
        starts, ends = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
        if len(starts):
            boxes.extend(shapely.box(x0 + (starts - .5) * step,
                y0 + (y - .5) * step, x0 + (ends - .5) * step,
                y0 + (y + .5) * step))
    return shapely.union_all(boxes) if boxes else shapely.GeometryCollection()


def refresh_scene(release, source_root, scene_id):
    from gr00t.rl.scene.scene_geometry import _flatten_scene_triangles
    import shapely
    from shapely.geometry import mapping

    started = time.time()
    release, source_root = Path(release), Path(source_root)
    canonical = release / scene_id / "canonical.usdc"
    status = json.loads((release / scene_id / "usd_status.json").read_text())
    if status.get("publication_recipe_version") != PUBLICATION_RECIPE_VERSION or status["status"] != "verified":
        raise ValueError("Current collision integration must finish first")
    original = source_root / scene_id / "support_semantics"
    if not (original / "semantic_index.json").is_file():
        raise ValueError("Missing maintained semantics: " + scene_id)
    directory = release / scene_id / "support_semantics"
    receipt_path = release / scene_id / "semantic_status.json"
    old_hashes = tree_hashes(original)
    digest = file_sha256(canonical)
    category_file = release / "recipe/support_semantic_categories.json"
    categories = json.loads(category_file.read_text())
    algorithm_sha256 = hashlib.sha256((file_sha256(__file__) + file_sha256(category_file)).encode()).hexdigest()
    if digest != status["canonical_sha256"]:
        raise ValueError("Verified collider asset changed before semantic refresh")
    if receipt_path.exists():
        prior = json.loads(receipt_path.read_text())
        if (prior.get("canonical_sha256") == digest and prior.get("source_files") == old_hashes
                and prior.get("algorithm_sha256") == algorithm_sha256
                and prior.get("output_files") == tree_hashes(directory)):
            return prior
    if directory.exists():
        shutil.rmtree(directory)
    shutil.copytree(original, directory, copy_function=link_or_copy,
                    ignore=shutil.ignore_patterns("derived"))
    index = json.loads((original / "semantic_index.json").read_text())
    prior_region_count = len(index["semantics"])
    info = json.loads((original / "geometry" / (scene_id + ".json")).read_text())
    support = json.loads((original / "support_grids" / (scene_id + ".json")).read_text())
    entities = json.loads((original / "entities_geometry.json").read_text())
    source_hash = status["source_sha256"]
    if not all(row["source_sha256"] == source_hash for row in (info, support, entities)):
        raise ValueError("Maintained semantic metadata does not match the source snapshot")
    catalog = info["mesh_catalog"]
    by_path = {row["path"]: row for row in catalog}
    asset_ids = {}
    for row in catalog:
        asset_ids.setdefault(row["asset"], len(asset_ids))
    if any(asset_ids[row["asset"]] != row["owner_id"] for row in support["objects"]):
        raise ValueError("Original support owner identity is inconsistent")
    points, faces, labels, pids, paths = _flatten_scene_triangles(canonical, return_prim_paths=True)
    classes, owners = [], []
    for path in paths:
        source_path = str(path).removesuffix("/__CollisionSimplified1mm")
        row = by_path[source_path]
        classes.append(row["raw_class"])
        owners.append(asset_ids[row["asset"]])
    selected = np.zeros(len(faces), bool)
    for start in range(0, len(faces), 32768):
        tri = points[faces[start:start + 32768]].astype(np.float64)
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        selected[start:start + len(tri)] = ((normal[:, 2] > .97 * np.linalg.norm(normal, axis=1))
            & (tri[:, :, 2].max(1) >= -.2) & (tri[:, :, 2].min(1) <= 1.35))
    ray_faces, face_owners = faces[selected], np.asarray(owners, np.int32)[pids[selected]]
    used, inverse = np.unique(ray_faces, return_inverse=True)
    mesh = wp.Mesh(points=wp.array(np.ascontiguousarray(points[used]), dtype=wp.vec3, device="cuda:0"),
                   indices=wp.array(inverse.astype(np.int32).reshape(-1), dtype=wp.int32, device="cuda:0"))
    grid = index["grid"]
    height, width = grid["shape"]
    size = height * width
    z_gpu, face_gpu = wp.empty(size, dtype=float, device="cuda:0"), wp.empty(size, dtype=int, device="cuda:0")
    wp.launch(_support_heights, dim=size, inputs=[mesh.id, width, float(grid["x0"]),
        float(grid["y0"]), float(grid["step_m"]), z_gpu, face_gpu], device="cuda:0")
    z, hit = z_gpu.numpy().reshape(height, width), face_gpu.numpy().reshape(height, width)
    valid = hit >= 0
    minimum = ndi.minimum_filter(np.where(valid, z, -np.inf), size=9, mode="constant", cval=-np.inf)
    maximum = ndi.maximum_filter(np.where(valid, z, np.inf), size=9, mode="constant", cval=np.inf)
    valid &= (z >= -.02) & (z <= 1.05) & (maximum - z < .006) & (z - minimum < .006)
    fresh_owners = np.full((height, width), -1, np.int32)
    fresh_owners[valid] = face_owners[hit[valid]]
    with np.load(original / "support_grids" / (scene_id + ".npz")) as old:
        arrays = {key: old[key].copy() for key in old.files}
        same_owner = valid & (old["owners"] == fresh_owners)
        prior_qualified = int((old["owners"] >= 0).sum())
        change = np.abs(z[same_owner] - old["heights"][same_owner])
        height_change = dict(maximum=float(change.max(initial=0.)),
            p50_p95_p99=np.quantile(change, [.5, .95, .99]).tolist() if len(change) else [])
    arrays["owners"] = fresh_owners
    arrays["heights"] = np.where(valid, z, np.nan).astype(np.float32)
    arrays["coarse"] = np.full((height, width), -1, np.int8)
    # The runtime consumes owners/heights. Coarse labels remain source labels.
    arrays["coarse"][valid] = np.where((labels[selected][hit[valid]] == 5) & (z[valid] < .12),
                                        0, labels[selected][hit[valid]])
    target = directory / "support_grids" / (scene_id + ".npz")
    temporary = target.with_name(target.stem + ".refresh.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(target)
    names = list(asset_ids)
    source_assets = {}
    for row in catalog:
        source_assets.setdefault(row["asset"], row)
    owned = fresh_owners[valid]
    order = np.argsort(owned, kind="stable")
    batches = np.split(order, np.flatnonzero(np.diff(owned[order])) + 1) if len(order) else []
    z_valid, hits_valid = z[valid], hit[valid]
    objects = []
    for batch in batches:
        owner_id = int(owned[batch[0]])
        asset = names[owner_id]
        source_row = source_assets[asset]
        primitives = np.unique(pids[selected][hits_valid[batch]])
        values = z_valid[batch]
        raw_class = re.sub(r"(?:_\d+)+$", "", source_row["raw_class"])
        objects.append(dict(asset=asset, owner_id=owner_id, raw_class=raw_class,
            category=categories["mapping"].get(raw_class, categories["default"]),
            source_primitives=[str(paths[i]) for i in primitives],
            height_min_m=float(values.min()), height_max_m=float(values.max()),
            median_height_m=float(np.median(values)), qualified_center_samples=len(batch),
            projected_area_m2=len(batch) * grid["step_m"] ** 2))
    support["objects"] = objects
    raw_stats, category_stats = {}, {}
    for row in objects:
        for key, destination in ((row["raw_class"], raw_stats), (row["category"], category_stats)):
            stats = destination.setdefault(key, dict(assets=0, projection_m2=0.))
            stats["assets"] += 1
            stats["projection_m2"] += row["projected_area_m2"]
    support.update(candidate_asset_count=len(objects), raw_class_stats=raw_stats,
        category_stats=category_stats,
        runtime_projection_m2={str(int(label)): float(count * grid["step_m"] ** 2)
            for label, count in zip(*np.unique(arrays["coarse"][valid], return_counts=True))})
    entries, masks, removed = [], [], 0
    for entry in index["semantics"]:
        row = copy.deepcopy(entry)
        with np.load(original / row["region_file"]) as data:
            shape = tuple(data["shape"])
            mask = np.unpackbits(data["mask_bits"], bitorder="little")[:np.prod(shape)].reshape(shape).astype(bool)
        y0, x0, y1, x1 = row["bbox_grid_yx"]
        before = int(mask.sum())
        mask &= same_owner[y0:y1, x0:x1]
        removed += before - int(mask.sum())
        if not mask.any():
            (directory / row["region_file"]).unlink()
            continue
        poly = _mask_polygon(mask, grid["x0"] + x0 * grid["step_m"],
                             grid["y0"] + y0 * grid["step_m"], grid["step_m"])
        heights = z[y0:y1, x0:x1][mask]
        row.update(qualified_centers=int(mask.sum()), center_cell_area_m2=float(mask.sum() * grid["step_m"] ** 2),
            height_min_m=float(heights.min()), height_max_m=float(heights.max()),
            components=int(ndi.label(mask)[1]), geometry=mapping(poly),
            geometry_hash=hashlib.sha256(shapely.to_wkb(poly)).hexdigest())
        target = directory / row["region_file"]
        temporary = target.with_name(target.stem + ".refresh.npz")
        np.savez_compressed(temporary, mask_bits=np.packbits(mask, bitorder="little"),
                            shape=np.array(shape), offset_yx=np.array([y0, x0]))
        temporary.replace(target)
        entries.append(row)
        masks.append(mask)
    membership = np.zeros((height, width), np.uint16)
    for row, mask in zip(entries, masks):
        y0, x0, y1, x1 = row["bbox_grid_yx"]
        membership[y0:y1, x0:x1] += mask
        row["overlapping_semantic_ids"] = []
    for i, row in enumerate(entries):
        a, b, c, d = row["bbox_grid_yx"]
        row["centers_with_multiple_semantics"] = int(((membership[a:c, b:d] > 1) & masks[i]).sum())
        for j in range(i + 1, len(entries)):
            other = entries[j]
            if row["room_id"] != other["room_id"]:
                continue
            e, f, g, h = other["bbox_grid_yx"]
            y0, x0, y1, x1 = max(a, e), max(b, f), min(c, g), min(d, h)
            if y0 < y1 and x0 < x1 and np.any(masks[i][y0-a:y1-a, x0-b:x1-b]
                                               & masks[j][y0-e:y1-e, x0-f:x1-f]):
                row["overlapping_semantic_ids"].append(other["id"])
                other["overlapping_semantic_ids"].append(row["id"])
    index["semantics"] = entries
    # Geometry labels remain tied to exactly preserved original Mesh opinions.
    for metadata in (info, support, entities):
        metadata.update(source_sha256=digest, previous_source_sha256=source_hash,
            collision_simplification_release=status["release_id"],
            semantic_geometry_basis="preserved_authored_visual_meshes",
            physical_support_reprobed=True)
    support.update(qualified_center_samples=int(valid.sum()),
                   semantic_region_cells_removed=removed)
    write_json_atomic(directory / "geometry" / (scene_id + ".json"), info)
    write_json_atomic(directory / "support_grids" / (scene_id + ".json"), support)
    write_json_atomic(directory / "entities_geometry.json", entities)
    write_json_atomic(directory / "semantic_index.json", index)
    write_json_atomic(directory / "publication.json", dict(scene=scene_id, source_sha256=digest,
        relations=json.loads((directory / "pilot_rules.json").read_text())["relations"],
        physical_support_reprobed=True, previous_source_sha256=source_hash))
    if tree_hashes(original) != old_hashes:
        raise ValueError("Original semantics changed during refresh")
    result = dict(scene_id=scene_id, verified=True, canonical_sha256=digest,
        algorithm_sha256=algorithm_sha256,
        source_files=old_hashes, output_files=tree_hashes(directory),
        semantic_regions=len(entries), prior_semantic_regions=prior_region_count,
        removed_region_cells=removed, support_cells_tested=size,
        qualified_support_cells=int(valid.sum()), prior_qualified_support_cells=prior_qualified,
        support_height_change_m=height_change, elapsed_s=time.time() - started)
    write_json_atomic(receipt_path, result)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, default=Path("/datasets/vlnverse_scenes"))
    parser.add_argument("--scene", required=True)
    args = parser.parse_args()
    import fcntl
    with (args.release / args.scene / "semantic_refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = refresh_scene(args.release, args.asset_root, args.scene)
    print(json.dumps({k: v for k, v in result.items() if k not in ("source_files", "output_files")}))
