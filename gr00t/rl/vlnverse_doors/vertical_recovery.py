"""Recover previously authorized floor/ceiling edits from current source CAD.

This is an offline geometric reconstruction, never a new physical acceptance
claim. Only assets carrying an existing vertical-clearance receipt are eligible.
"""

import json
from pathlib import Path

import numpy as np


def _clip_footprint(polygon, footprint):
    """Clip in XY against a convex CCW sweep polygon, retaining exact Z."""
    for start, end in zip(footprint, np.roll(footprint, -1, axis=0)):
        if not len(polygon):
            break
        edge = end - start
        distance = lambda p: edge[0] * (p[1] - start[1]) - edge[1] * (p[0] - start[0])
        result = []
        previous = polygon[-1]
        before = distance(previous)
        for point in polygon:
            after = distance(point)
            if (before >= 0) != (after >= 0):
                result.append(previous + before / (before - after) * (point - previous))
            if after >= 0:
                result.append(point)
            previous, before = point, after
        polygon = np.asarray(result).reshape(-1, 3)
    return polygon


def survey(candidate, scene):
    from pxr import Usd, UsdGeom, UsdPhysics
    from .initial_clearance import collision_triangles, panel_envelope
    from scipy.spatial import ConvexHull

    native = Usd.Stage.Open(candidate['generated_usd'])
    basis, expanded_low, expanded_high, thickness = panel_envelope(native, candidate)
    margin = np.array([thickness / 2, .002, .002])
    low, high = expanded_low + margin, expanded_high - margin
    hinge = np.asarray(next(h['world_position_m'] for h in candidate['all_original_hinge_markers']
                            if h['path'] == candidate['source_structure']['hinge_marker']))[:2]
    corners = (np.array([[x, y, 0.] for x in (low[0], high[0])
                         for y in (low[1], high[1])]) @ basis.T)[:, :2]
    cloud = []
    for angle in np.radians(np.arange(81)) * candidate['binding']['opening_world_z_sign']:
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        cloud.append((corners - hinge) @ rotation.T + hinge)
    cloud = np.concatenate(cloud)
    footprint = cloud[ConvexHull(cloud).vertices]
    sweep_low, sweep_high = footprint.min(0), footprint.max(0)
    cache = UsdGeom.XformCache()
    records = []
    for prim in scene.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        parts = [part.lower() for part in str(prim.GetPath()).split('/')]
        kind = ('floor' if any(p.startswith('floor_') for p in parts) else
                'ceiling' if any(p.startswith('ceiling_') for p in parts) else None)
        if kind is None:
            continue
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.CollisionAPI):
            owner = owner.GetParent()
        if not owner or UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get() is False:
            continue
        triangles = collision_triangles(prim, cache)
        if not len(triangles):
            continue
        near = (triangles.max(1)[:, :2] >= sweep_low).all(1) & (triangles.min(1)[:, :2] <= sweep_high).all(1)
        heights = []
        for triangle in triangles[near]:
            polygon = _clip_footprint(triangle, footprint)
            if len(polygon) >= 3:
                heights.extend(polygon[:, 2].tolist())
        if heights:
            records.append(dict(kind=kind, mesh=str(prim.GetPath()), owner=str(owner.GetPath()),
                                surface_low_m=min(heights), surface_high_m=max(heights)))
    floors = [r['surface_high_m'] for r in records if r['kind'] == 'floor']
    ceilings = [r for r in records if r['kind'] == 'ceiling' and r['surface_low_m'] < high[2] + .002]
    return dict(panel_bottom_m=float(low[2]), panel_top_m=float(high[2]),
                footprint_basis='convex_envelope_of_positive_opening_0_to_80deg_1deg_samples',
                floor_top_m=max(floors) if floors else None,
                ceiling_owners=sorted({r['owner'] for r in ceilings}), surfaces=records)


def restore_one(task):
    import hashlib
    from pxr import Usd
    from .collision_clearance import derive_candidate, derive_ceiling_scene
    from .asset_recovery import _audit_candidate, recovered_base_candidate

    row, configured, output = task
    if not row.get('collision_vertical_clearance'):
        raise ValueError('No historical vertical-clearance authorization on this asset')
    scene_id, name = row['asset_id'].split(':')
    original = recovered_base_candidate(configured, row)
    candidate = json.loads(original.read_text())
    source = Path(row['source_usd'])
    scene = Usd.Stage.Open(str(source))
    measured = survey(candidate, scene)
    folder = Path(output) / scene_id
    folder.mkdir(parents=True, exist_ok=True)
    floor_result = dict(status='no_floor_intrusion')
    floor = measured['floor_top_m']
    if floor is not None and floor + .002 >= measured['panel_bottom_m']:
        # The later explicit nine-door authorization is retained in the ledger;
        # it supersedes the original 10mm limit only for those recorded assets.
        extended = 'remaining_floor_raise_9_20261111' in row['collision_vertical_clearance'].get('receipt', '')
        max_intrusion = float('inf') if extended else .01
        floor_result = derive_candidate(candidate, folder / (name + '.usdc'), floor,
                                        max_intrusion_m=max_intrusion)
        if floor_result['status'] == 'floor_over_10mm_report_only':
            return dict(asset_id=row['asset_id'], status='vertical_review_required',
                        survey=measured, floor_result=floor_result)
        if floor_result['status'] == 'derived_collision_candidate':
            candidate = json.loads(Path(floor_result['result_path']).read_text())
            # derive_candidate is shared with diagnostics. Publication remains
            # gated by the full bank audit, not a diagnostic-only loader bypass.
            candidate['diagnostic_only'] = False
            candidate['collision_only_clearance']['diagnostic_only'] = False
    ceiling_result = None
    if measured['ceiling_owners']:
        ceiling_result = derive_ceiling_scene(
            source, folder / (name + '_scene.usda'), measured['ceiling_owners'], measured['panel_top_m'])
        candidate['source_structure']['collision_scene_usd'] = ceiling_result['path']
    candidate['source_structure']['source_usd'] = str(source)
    candidate['vertical_restoration_verified'] = dict(
        basis='source_triangle_height_reconstruction_of_recorded_authorization',
        survey=measured, floor_result=floor_result, ceiling_result=ceiling_result,
        original_receipt=row['collision_vertical_clearance'], physical_retest_performed=False,
        parent_candidate=str(original), parent_sha256=hashlib.sha256(original.read_bytes()).hexdigest())
    _audit_candidate(candidate)
    path = folder / (name + '.json')
    path.write_text(json.dumps(candidate, indent=2) + '\n')
    return dict(asset_id=row['asset_id'], status='vertical_restored', candidate=str(path),
                floor_result=floor_result['status'], ceiling_changed=bool(ceiling_result))


def restore_bank(selection_path, configured, output, *, workers=8):
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .asset_bank import load_accepted_roster
    rows = [r for r in load_accepted_roster(selection_path)
            if r.get('collision_vertical_clearance')]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(restore_one, (r, configured, str(output))): r for r in rows}
        for job in as_completed(jobs):
            try:
                results.append(job.result())
            except Exception as error:
                results.append(dict(asset_id=jobs[job]['asset_id'], status='vertical_error',
                                    error_type=type(error).__name__, error=str(error)))
            progress = dict(target=len(rows), finished=len(results), runtime_published=False, results=results)
            temporary = output / 'vertical_progress.json.tmp'
            temporary.write_text(json.dumps(progress, indent=2) + '\n')
            temporary.replace(output / 'vertical_progress.json')
            print('VERTICAL_RECOVERY', len(results), len(rows), results[-1]['status'], flush=True)
    return results
