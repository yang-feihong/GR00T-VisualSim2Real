"""Restore recorded width/height frame affines, never choose a new gap."""

import hashlib
import json
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed


def restore_one(task):
    import numpy as np
    from pxr import Gf, Usd, UsdGeom
    from .asset_normalization import normalize_meshes
    from .candidate_catalog import measure_candidate
    from .source_geometry import mesh_digest

    accepted, root = task
    root = Path(root)
    scene, name = accepted['asset_id'].split(':')
    source = root / 'configured' / scene / (name + '.json')
    candidate = json.loads(source.read_text())
    candidate['source_structure']['source_usd'] = accepted['source_usd']
    measured = measure_candidate(candidate, source, root / 'unused.npz')
    expected = np.asarray(accepted['source_frame_bounds_door_axes_m'])
    actual = np.asarray(measured['source_frame_bounds_door_axes_m'])
    if np.max(np.abs(expected - actual)) <= 2e-6:
        return dict(asset_id=accepted['asset_id'], status='original_frame_matches')
    folder = root / 'frame_restored' / scene
    folder.mkdir(parents=True, exist_ok=True)
    usd = folder / (name + '.usdc')
    shutil.copyfile(candidate['generated_usd'], usd)
    stage = Usd.Stage.Open(str(usd))
    candidate['generated_usd'] = str(usd)
    mount_changes = []
    if np.max(np.abs(expected[:, 0] - actual[:, 0])) > 2e-6:
        from .mount_recovery import restore_mount_ownership
        mount_changes = restore_mount_ownership(stage, candidate)
        stage.GetRootLayer().Save()
        measured = measure_candidate(candidate, source, root / 'unused.npz')
        actual = np.asarray(measured['source_frame_bounds_door_axes_m'])
    if np.max(np.abs(expected[:, 0] - actual[:, 0])) > 2e-6:
        raise ValueError('Frame recovery has an unexplained normal-axis change')
    scale = float((expected[1, 1] - expected[0, 1]) / (actual[1, 1] - actual[0, 1]))
    if scale < 1.:
        raise ValueError('Recorded frame is narrower than source CAD')
    offset = float(expected[0, 1] - scale * actual[0, 1])
    tangent = np.r_[measured['tangent_xy'], 0.]
    affine = np.eye(4)
    affine[:3, :3] += (scale - 1.) * np.outer(tangent, tangent)
    affine[3, :3] = offset * tangent
    # The recovered original apply_two_axis_gaps.py also expanded Z about
    # the leaf center. Both affine parameters are fixed by the saved bounds.
    zscale = float((expected[1, 2] - expected[0, 2]) / (actual[1, 2] - actual[0, 2]))
    if zscale < 1. - 1e-6:
        raise ValueError('Recorded frame is vertically smaller than source CAD')
    affine[2, 2] = zscale
    affine[3, 2] = expected[0, 2] - zscale * actual[0, 2]
    cache = UsdGeom.XformCache()
    paths = set()
    for row in candidate['assembly']['copied_geometry']:
        if row['body'] != 'source_frame':
            continue
        prim = stage.GetPrimAtPath(row['destination_prim'])
        if not prim.IsA(UsdGeom.Mesh):
            continue
        world = np.asarray(cache.GetLocalToWorldTransform(prim))
        parent_inverse = np.asarray(cache.GetLocalToWorldTransform(prim.GetParent()).GetInverse())
        matrix = world @ affine @ parent_inverse
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(*matrix.flatten()))
        paths.add(str(prim.GetPath()))
    normalization = normalize_meshes(stage, paths=paths)
    cache = UsdGeom.XformCache()
    for row in candidate['assembly']['copied_geometry']:
        if row['destination_prim'] in paths:
            prim = stage.GetPrimAtPath(row['destination_prim'])
            row['geometry_sha256'] = mesh_digest(prim)
            row['source_world_transform'] = np.asarray(cache.GetLocalToWorldTransform(prim)).tolist()
    stage.GetRootLayer().Save()
    candidate['generated_usd'] = str(usd)
    destination = usd.with_suffix('.json')
    final = measure_candidate(candidate, destination, root / 'unused.npz')
    error = float(np.max(np.abs(np.asarray(final['source_frame_bounds_door_axes_m']) - expected)))
    if error > 2e-6:
        raise ValueError('Restored frame bounds differ from accepted ledger')
    candidate['frame_width_restoration'] = dict(
        method='recorded_uniform_width_height_affine_expansion_of_static_source_frame',
        evidence='accepted_frame_axis_bounds_and_recovered_apply_two_axis_gaps_recipe',
        width_scale=scale, width_offset_m=offset, accepted_bounds=expected.tolist(),
        height_scale=zscale, height_offset_m=float(affine[3, 2]),
        restored_mount_ownership=mount_changes,
        max_bounds_error_m=error, normalization=normalization,
        source_candidate=str(source), source_candidate_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    destination.write_text(json.dumps(candidate, indent=2) + '\n')
    return dict(asset_id=accepted['asset_id'], status='frame_restored',
                candidate=str(destination), max_bounds_error_m=error)


def restore_bank(selection_path, root, *, workers=8):
    from .asset_bank import load_accepted_roster
    rows = load_accepted_roster(selection_path)
    root = Path(root)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(restore_one, (r, str(root))): r for r in rows}
        for job in as_completed(jobs):
            try:
                results.append(job.result())
            except Exception as error:
                results.append(dict(asset_id=jobs[job]['asset_id'], status='frame_error',
                                    error_type=type(error).__name__, error=str(error)))
    receipt = dict(target=len(rows), finished=len(results), runtime_published=False, results=results)
    (root / 'frame_restoration_audit.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return results
