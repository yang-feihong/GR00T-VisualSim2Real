"""Versioned experimental conditions and deterministic orientation selection."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import math
import numpy as np

PROTOCOL_ID = 'pick_object_controlled_reviewed_classes_v2'
HEIGHTS_M = (.35, .45, .55, .65)
HEADINGS_DEG = (0, 180, 90, 270)
MAX_POSES = 4
HOLD_SECONDS = 2.
TAIL_SECONDS = 1.
MIN_COMFORT_MARGIN_RAD = .15
MIN_ACTUAL_GRAVITY_CHANGE_DEG = 20.


def source_fingerprint(asset):
    """Fingerprint native physics geometry/mass; controller edits do not revoke a baseline."""
    from gr00t.rl.pick.assets import ASSET_ROOT
    asset = asset.get('_variant_source', asset)
    source = asset.get('source_instance_id', asset.get('instance_id', asset['name']))
    directory = Path(asset.get('usd_path', ASSET_ROOT / source / 'object.usda')).parent
    if not (directory / 'object.usda').is_file():
        directory = ASSET_ROOT / source
    paths = [directory/name for name in ('object.usda', 'collision_support.npy', 'collision_faces.npy')]
    key = tuple((str(path),path.stat().st_mtime_ns,path.stat().st_size) for path in paths)
    return _fingerprint(tuple(asset['size_m']), float(asset['mass_kg']), key)


@lru_cache(maxsize=512)
def _fingerprint(size, mass, files):
    digest = hashlib.sha256()
    digest.update(json.dumps({'size_m':list(size), 'mass_kg':mass}, sort_keys=True).encode())
    for path, _, _ in files:
        digest.update(Path(path).name.encode())
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()



def select_pose_indices(rotations, probabilities):
    """Match the 2026-11-09 baseline: three directed normals plus a novel gravity axis.

    Four is an explicit sampling cap, not a count of physical resting-pose classes.
    The first three samples are separated by >=15deg. The fourth adds a gravity
    axis (opposite normals already count as the same axis at this final step).
    """
    rotations = np.asarray(rotations)
    if not len(rotations):
        raise ValueError('Geometry supplied no candidate resting orientation')
    normals = rotations[:, 2, :]
    selected = [int(np.argmax(probabilities))]
    while len(selected) < min(3, len(rotations)):
        distance = np.arccos(np.clip(normals @ normals[selected].T, -1, 1)).min(1)
        distance[selected] = -1
        index = int(np.argmax(distance))
        if distance[index] < math.radians(15):
            break
        selected.append(index)
    if len(selected) == 3 and len(rotations) > 3:
        distance = np.arccos(np.clip(np.abs(normals @ normals[selected].T), -1, 1)).min(1)
        distance[selected] = -1
        index = int(np.argmax(distance))
        if distance[index] >= math.radians(15):
            selected.append(index)
    return selected


def measure_pose_catalog(asset):
    """Predict candidate resting faces from installed native convex collision geometry."""
    import trimesh
    directory = Path(asset['usd_path']).parent
    mesh = trimesh.Trimesh(np.load(directory/'collision_support.npy'), np.load(directory/'collision_faces.npy'), process=False)
    transforms, probabilities = mesh.compute_stable_poses(sigma=0, n_samples=1)
    rotations = np.asarray(transforms)[:, :3, :3]
    return {'asset':asset['name'], 'natural_stable_pose_count':len(rotations),
            'rotations':rotations.tolist(), 'probabilities':probabilities.tolist(),
            'systematic_representative_indices':select_pose_indices(rotations, probabilities),
            'source_fingerprint':source_fingerprint(asset)}


def frames_for_seconds(seconds, dt):
    """Avoid one extra frame from timestamp subtraction's floating-point roundoff."""
    if dt <= 0:
        raise ValueError('Simulation dt must be positive')
    return max(1, math.ceil(seconds / dt - 1e-6))


def reviewed_pose_catalog(asset):
    """Evaluation and runtime share the asset-review catalog, without geometric rediscovery."""
    from gr00t.rl.pick.settled_poses.catalog import classes_for_asset
    entry=classes_for_asset(asset)
    return {'asset':asset['name'],'source_fingerprint':entry['source_fingerprint'],
            'settled_catalog_id':entry['catalog_id'],'physical_settled_class_count':len(entry['classes']),
            'rotations':[c['rotation'] for c in entry['classes']],
            'systematic_representative_indices':list(range(len(entry['classes'])))}
