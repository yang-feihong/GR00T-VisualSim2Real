"""Stage the union of accepted room clearances without publishing source assets."""
import argparse
import hashlib
import json
import time
from pathlib import Path


def _restore_earlier_room_clearances(scene, records, candidates, source):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
    from gr00t.rl.vlnverse_doors.collision_clearance import _overlay, _collision_clone, author_ceiling_clearance
    from gr00t.rl.vlnverse_doors.source_geometry import mesh_digest

    constraints, owners, reports = {}, set(), []
    for record, candidate in zip(records, candidates, strict=True):
        initial = candidate['initial_clearance']
        parent_path = Path(initial['source_candidate'])
        expected = initial.get('source_candidate_sha256')
        if expected and hashlib.sha256(parent_path.read_bytes()).hexdigest() != expected:
            raise ValueError('Door clearance predecessor changed: ' + record['id'])
        parent = json.loads(parent_path.read_text())
        restoration = parent.get('vertical_restoration_verified')
        if candidate.get('vertical_restoration_verified') and not (
                isinstance(restoration, dict) and 'survey' in restoration and 'floor_result' in restoration):
            raise ValueError('Unverified vertical restoration: ' + record['id'])
        parent_scene = parent['source_structure'].get('collision_scene_usd', source)
        if Path(parent_scene).resolve() == Path(source).resolve():
            continue
        ceiling = restoration.get('ceiling_result') if restoration else None
        if (not ceiling or Path(ceiling['source']).resolve() != Path(source).resolve()
                or Path(ceiling['path']).resolve() != Path(parent_scene).resolve()):
            raise ValueError('Earlier room derivative requires a separate merge audit: ' + parent_scene)
        selected = restoration['survey']['ceiling_owners']
        expected_layer, expected_scene = _overlay(source)
        reconstructed = author_ceiling_clearance(expected_scene, selected,
            ceiling['door_top_m'] + ceiling['clearance_m'])
        actual_layer = Sdf.Layer.FindOrOpen(str(parent_scene))
        if actual_layer.ExportToString() != expected_layer.ExportToString() or reconstructed != ceiling['edits']:
            raise ValueError('Earlier room layer differs from its authorized ceiling receipt: ' + parent_scene)
        existing = Usd.Stage.Open(actual_layer)
        owners.update(selected)
        for edit in ceiling['edits']:
            key = edit['original']
            saved = dict(edit, asset_id=record['id'],
                         proxy_sha256=mesh_digest(existing.GetPrimAtPath(edit['collision'])))
            if key not in constraints or edit['after_z_min_m'] > constraints[key]['after_z_min_m']:
                constraints[key] = saved
        reports.append(dict(asset_id=record['id'], source_layer=str(parent_scene),
                            exact_predecessor_reconstruction=True, edits=len(ceiling['edits'])))
    for path, constraint in sorted(constraints.items()):
        prim = scene.GetPrimAtPath(path)
        if mesh_digest(prim) != constraint['visible_geometry_sha256']:
            raise ValueError('Source ceiling geometry changed: ' + path)
        edit = _collision_clone(scene, prim, constraint['collision'], constraint['after_z_min_m'])
        if not edit or mesh_digest(scene.GetPrimAtPath(edit['collision'])) != constraint['proxy_sha256']:
            raise ValueError('Merged ceiling differs from the strongest authorized edit: ' + path)
    for path in sorted(owners):
        prim = scene.GetPrimAtPath(path)
        if prim.HasAPI(UsdPhysics.CollisionAPI) and not prim.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    return reports


def stage_clearance(catalog, scene_id, output):
    import numpy as np
    from pxr import Usd
    from gr00t.rl.vlnverse_doors.collision_clearance import _overlay
    from gr00t.rl.vlnverse_doors.initial_clearance import clear_colliders

    records = [r for r in json.loads(Path(catalog).read_text())['doorways'] if r['scene_id'] == scene_id]
    if not records:
        raise ValueError('No catalog records in scene: ' + scene_id)
    candidates = []
    for record in records:
        raw = Path(record['native_candidate_result']).read_bytes()
        expected = record.get('native_candidate_sha256')
        if expected and hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('Published native candidate changed: ' + record['id'])
        candidates.append(json.loads(raw))
    source = records[0]['source_usd']
    expected = records[0].get('source_root_sha256')
    if expected and hashlib.sha256(Path(source).read_bytes()).hexdigest() != expected:
        raise ValueError('Scene source changed before clearance compilation')
    layer, stage = _overlay(source)
    # Replaced doors must not become room-collision inputs for another door.
    for record in records:
        prim = stage.GetPrimAtPath(record['source_prim'])
        if not prim:
            raise ValueError('Missing source door: ' + record['source_prim'])
        prim.SetActive(False)
    vertical_reports = _restore_earlier_room_clearances(stage, records, candidates, source)
    reports = []
    for record, candidate in zip(records, candidates, strict=True):
        receipt = candidate['initial_clearance']
        if not receipt.get('geometric_verification_passed'):
            raise ValueError('Unverified door clearance: ' + record['id'])
        edits, inspected = clear_colliders(stage, np.asarray(receipt['basis']),
            np.asarray(receipt['cut_low']), np.asarray(receipt['cut_high']))
        reports.append(dict(asset_id=record['id'], edits=edits, inspected=inspected))
    output = Path(output)
    if output.resolve() == Path(source).resolve():
        raise ValueError('Diagnostic staging cannot overwrite source scene')
    output.parent.mkdir(parents=True, exist_ok=True)
    layer.Export(str(output))
    reopened = Usd.Stage.Open(str(output))
    for candidate in candidates:
        receipt = candidate['initial_clearance']
        remaining, _ = clear_colliders(reopened, np.asarray(receipt['basis']),
            np.asarray(receipt['cut_low']) + 1e-6, np.asarray(receipt['cut_high']) - 1e-6,
            verify_only=True)
        if remaining:
            raise ValueError('Merged room clearance failed: ' + candidate['asset_id'])
    result = dict(scene_id=scene_id, diagnostic_only=True, published=False,
        source=source, source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        staged=str(output), staged_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        verified_doors=len(records), original_doors_disabled=len(records), reports=reports,
        earlier_room_clearances=vertical_reports,
        vertical_restoration_doors=sum(bool(candidate.get('vertical_restoration_verified')) for candidate in candidates))
    output.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def _stage_one_scene(job):
    catalog, digest, scene_id, output = job
    started = time.monotonic()
    try:
        if hashlib.sha256(Path(catalog).read_bytes()).hexdigest() != digest:
            raise ValueError('Runtime catalog changed during offline bank preparation')
        result = stage_clearance(catalog, scene_id, output)
        return dict(scene_id=scene_id, status='verified', output=str(output),
                    doors=result['verified_doors'], vertical_restorations=result['vertical_restoration_doors'],
                    earlier_layers=len(result['earlier_room_clearances']), elapsed_s=time.monotonic() - started)
    except Exception as error:
        return dict(scene_id=scene_id, status='failed', error_type=type(error).__name__,
                    error=str(error), elapsed_s=time.monotonic() - started)


def stage_bank(catalog, output, workers):
    from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
    import multiprocessing

    catalog, output = Path(catalog).resolve(), Path(output).resolve()
    digest = hashlib.sha256(catalog.read_bytes()).hexdigest()
    records = json.loads(catalog.read_text())['doorways']
    scenes = sorted({row['scene_id'] for row in records})
    output.mkdir(parents=True, exist_ok=True)
    results = []
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = {pool.submit(_stage_one_scene, (str(catalog), digest, scene, str(output / (scene + '.usda'))))
                   for scene in scenes}
        while pending:
            done, pending = wait(pending, timeout=30., return_when=FIRST_COMPLETED)
            for future in done:
                results.append(future.result())
            progress = dict(target_scenes=len(scenes), target_doors=len(records),
                finished_scenes=len(results), verified_scenes=sum(r['status'] == 'verified' for r in results),
                verified_doors=sum(r.get('doors', 0) for r in results if r['status'] == 'verified'),
                elapsed_s=time.monotonic() - started, catalog_sha256=digest,
                diagnostic_only=True, published=False, results=sorted(results, key=lambda r: r['scene_id']))
            temporary = output / 'progress.json.tmp'
            temporary.write_text(json.dumps(progress, indent=2) + '\n')
            temporary.replace(output / 'progress.json')
            print('ROOM_CLEARANCE_BANK', json.dumps({k: v for k, v in progress.items() if k != 'results'}), flush=True)
    if (progress['verified_doors'] != len(records) or progress['verified_scenes'] != len(scenes)
            or hashlib.sha256(catalog.read_bytes()).hexdigest() != digest):
        raise ValueError('Incomplete or changed scene-clearance bank; nothing published')
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', default='/datasets/vlnverse_scenes/door_assets/runtime_doorways.json')
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--scene')
    selection.add_argument('--all-scenes', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    if args.all_scenes:
        stage_bank(args.catalog, args.output, args.workers)
        return
    result = stage_clearance(args.catalog, args.scene, args.output)
    print(json.dumps({k: v for k, v in result.items() if k != 'reports'}), flush=True)


if __name__ == '__main__':
    main()
