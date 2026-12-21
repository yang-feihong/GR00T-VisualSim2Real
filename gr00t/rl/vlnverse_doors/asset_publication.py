"""Audit recovered assets against the pinned ledger before runtime publication."""

import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_record(task):
    import numpy as np
    from .asset_recovery import _audit_candidate
    from .candidate_catalog import measure_candidate
    from .final_selection import INITIAL_CLEARANCE_RULE

    accepted, root = task
    root = Path(root)
    scene, key = accepted['asset_id'].split(':')
    path = root / 'cleared' / scene / (key + '.json')
    candidate = json.loads(path.read_text())
    _audit_candidate(candidate)
    receipt = candidate['initial_clearance']
    if (candidate['asset_id'] != accepted['asset_id']
            or receipt['rule'] != INITIAL_CLEARANCE_RULE
            or receipt['geometric_verification_passed'] is not True):
        raise ValueError('recovered_clearance_receipt_mismatch')
    grid = root / 'runtime_grids' / scene / (key + '.npz')
    measured = measure_candidate(candidate, path, grid)
    differences = {}
    for field in ('center', 'normal_xy', 'hinge_position', 'leaf_width_m', 'leaf_height_m',
                  'panel_thickness_m', 'source_frame_dimensions_m'):
        error = float(np.max(np.abs(np.asarray(measured[field]) - np.asarray(accepted[field]))))
        if error > 2e-6:
            differences[field] = dict(expected=accepted[field], measured=measured[field], max_error=error)
    for field in ('hinge_side', 'opening_world_z_sign', 'source_leaf_prim', 'source_hinge_marker'):
        if measured[field] != accepted[field]:
            differences[field] = dict(expected=accepted[field], measured=measured[field])
    if differences:
        return dict(asset_id=accepted['asset_id'], status='geometry_review_required', differences=differences)
    record = dict(accepted)
    for field in ('door_top_wall_clearance', 'door_intrusion_clearance', 'collision_vertical_clearance',
                  'body_only_collision_grid'):
        record.pop(field, None)
    record.update(native_candidate_result=str(path), collision_grid=str(grid), goal_open_angle_deg=80.,
                  native_candidate_sha256=_sha(path), runtime_geometry_sha256=_sha(candidate['generated_usd']),
                  runtime_binding_sha256=_sha(candidate['source_checkpoint']),
                  source_root_sha256=_sha(record['source_usd']),
                  collision_scene_usd=candidate['source_structure']['collision_scene_usd'],
                  initial_clearance=dict(rule=INITIAL_CLEARANCE_RULE,
                                         geometric_verification_passed=True,
                                         physical_retest_performed=False, receipt=str(path)))
    return dict(asset_id=record['asset_id'], status='geometry_verified', record=record)


def prepare_catalog(selection_path, root, *, workers=8):
    from .asset_bank import load_accepted_roster
    from .final_selection import FINAL_SELECTION_SHA256, INITIAL_CLEARANCE_RULE

    rows = load_accepted_roster(selection_path)
    root = Path(root)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(audit_record, (row, str(root))): row for row in rows}
        for job in as_completed(jobs):
            try:
                results.append(job.result())
            except Exception as error:
                results.append(dict(asset_id=jobs[job]['asset_id'], status='audit_error',
                                    error_type=type(error).__name__, error=str(error)))
            if len(results) % 50 == 0:
                print('PUBLICATION_AUDIT', len(results), len(rows), flush=True)
    audit = dict(target=len(rows), finished=len(results), runtime_published=False, results=results)
    (root / 'geometry_recovery_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    if any(r['status'] != 'geometry_verified' for r in results):
        raise ValueError('Recovered geometry requires review; runtime catalog not published')
    records = sorted((r['record'] for r in results), key=lambda r: r['asset_id'])
    pending = dict(schema='vlnverse_doorways_v1', selection_contract='user_final_1187_v1',
                   selection_sha256=FINAL_SELECTION_SHA256, initial_clearance_rule=INITIAL_CLEARANCE_RULE,
                   doors=len(records), scenes=len({r['scene_id'] for r in records}),
                   geometry_policy='adapted_native_candidate_required', scene_corrections='baked_into_source_assets',
                   initial_connectivity='root_position_to_door_center_segment_no_inflation',
                   doorways=records)
    (root / 'runtime_doorways.pending.json').write_text(json.dumps(pending, indent=2) + '\n')
    return pending


def _build_grid(record):
    from .candidate_catalog import build_candidate_grid
    from gr00t.rl.scene.collision_grid import CollisionGrid
    path = Path(record['collision_grid'])
    receipt = path.with_suffix('.json')
    identity = dict(asset_id=record['asset_id'], geometry=record['runtime_geometry_sha256'],
                    candidate=record['native_candidate_sha256'], collision_scene=record['collision_scene_usd'],
                    resolution=record['resolution_m'], center=record['center'],
                    source_root_sha256=record.get('source_root_sha256'))
    if path.is_file() and receipt.is_file() and json.loads(receipt.read_text()).get('identity') == identity:
        saved = json.loads(receipt.read_text())
        grid = CollisionGrid.load(path)
        if saved.get('collision_grid_bounds_xy_m') is not None:
            record['collision_grid_bounds_xy_m'] = saved['collision_grid_bounds_xy_m']
        if grid.occupied.size > 16000000:
            grid = build_candidate_grid(record)
    else:
        grid = build_candidate_grid(record)
    if not grid.occupied.any():
        raise ValueError('empty_runtime_collision_grid')
    result = dict(asset_id=record['asset_id'], status='grid_verified', path=str(path),
                  grid_sha256=_sha(path), shape=list(grid.occupied.shape), identity=identity)
    if record.get('collision_grid_bounds_xy_m') is not None:
        result['collision_grid_bounds_xy_m'] = record['collision_grid_bounds_xy_m']
    receipt.write_text(json.dumps(result, indent=2) + '\n')
    return result


def build_and_publish(root, *, workers=8):
    """Publish only a complete bank with every measured grid and dependency."""
    from .asset_bank import load_accepted_roster
    from .final_selection import INITIAL_CLEARANCE_RULE
    root = Path(root)
    accepted = load_accepted_roster(root / 'accepted_selection.json')
    pending = json.loads((root / 'runtime_doorways.pending.json').read_text())
    from .revision_publication import require_revision_preserved
    current = root / 'runtime_doorways.json'
    if current.exists():
        require_revision_preserved(json.loads(current.read_text()), pending)
    if ({r['asset_id'] for r in pending['doorways']} != {r['asset_id'] for r in accepted}
            or pending.get('initial_clearance_rule') != INITIAL_CLEARANCE_RULE):
        raise ValueError('Pending runtime scope mismatch')
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(_build_grid, r): r for r in pending['doorways']}
        for job in as_completed(jobs):
            try:
                results.append(job.result())
            except Exception as error:
                results.append(dict(asset_id=jobs[job]['asset_id'], status='grid_error',
                                    error_type=type(error).__name__, error=str(error)))
            progress = dict(target=len(accepted), finished=len(results), runtime_published=False, results=results)
            temporary = root / 'grid_build_audit.json.tmp'
            temporary.write_text(json.dumps(progress, indent=2) + '\n')
            temporary.replace(root / 'grid_build_audit.json')
            print('RUNTIME_GRIDS', len(results), len(accepted), results[-1]['status'], flush=True)
    if any(r['status'] != 'grid_verified' for r in results):
        raise ValueError('Runtime grids incomplete; catalog not published')
    by_id = {r['asset_id']: r for r in results}
    for record in pending['doorways']:
        if by_id[record['asset_id']].get('collision_grid_bounds_xy_m') is not None:
            record['collision_grid_bounds_xy_m'] = by_id[record['asset_id']]['collision_grid_bounds_xy_m']
        candidate = json.loads(Path(record['native_candidate_result']).read_text())
        for path, expected in ((record['native_candidate_result'], record['native_candidate_sha256']),
                               (candidate['generated_usd'], record['runtime_geometry_sha256']),
                               (candidate['source_checkpoint'], record['runtime_binding_sha256'])):
            if _sha(path) != expected:
                raise ValueError('Asset changed during grid build:' + str(path))
    temporary = root / 'runtime_doorways.json.tmp'
    from .exclusions import annotate_catalog
    pending = annotate_catalog(pending)
    temporary.write_text(json.dumps(pending, indent=2) + '\n')
    temporary.replace(root / 'runtime_doorways.json')
    progress.update(runtime_published=True)
    (root / 'grid_build_audit.json').write_text(json.dumps(progress, indent=2) + '\n')
    return pending
