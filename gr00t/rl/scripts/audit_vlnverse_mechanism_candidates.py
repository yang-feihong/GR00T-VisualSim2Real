"""Reopen every candidate, audit exact source geometry and explain pending cases."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def audit_one(args):
    import numpy as np
    from pxr import Usd, UsdGeom
    from gr00t.rl.vlnverse_doors.source_geometry import audit_saved_geometry
    from gr00t.rl.vlnverse_doors.native_articulation import audit_native_initial_geometry
    from gr00t.rl.vlnverse_doors.handle_evidence import describe_unresolved_hardware
    entry, root = args
    root = Path(root)
    path = Path(entry['result_path'])
    result = json.loads(path.read_text())
    record = json.loads(Path(result['source_checkpoint']).read_text())
    stage = Usd.Stage.Open(record['geometry_usd'])
    source_audit = audit_saved_geometry(stage, record)
    mount_audit=None
    if record.get('mount_correction'):
        from gr00t.rl.vlnverse_doors.handle_mounting import audit_mount_translation
        mount_audit=audit_mount_translation(stage,record)
    side_audit=None
    if record.get('side_alignment_correction'):
        from gr00t.rl.vlnverse_doors.side_alignment import audit_side_alignment
        side_audit=audit_side_alignment(stage,record)
    review = None
    assembly_audit = None
    if entry['status'] == 'articulation_candidate_generated':
        assembly_audit = audit_native_initial_geometry(Usd.Stage.Open(result['generated_usd']), result['assembly']['copied_geometry'])
    elif entry['status'] == 'handle_geometry_unresolved':
        scene = json.loads((root/'all_assets_v2/scenes'/(entry['scene_id']+'.json')).read_text())
        asset = next(a for a in scene['assets'] if a['asset_id'] == entry['asset_id'])
        structure = result['source_structure']
        group = next(g for g in asset['groups'] if g['path'] == structure['leaf_group'])
        hinge = next(h['world_position_m'] for h in asset['hinge_markers'] if h['path'] == structure['hinge_marker'])
        cache = UsdGeom.XformCache()
        clouds, paths = [], []
        for row in record['meshes']:
            if row['role'] != 'moving_leaf_including_hardware':
                continue
            prim = stage.GetPrimAtPath(row['destination_prim'])
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            xf = np.asarray(cache.GetLocalToWorldTransform(prim))
            clouds.append(points @ xf[:3, :3]+xf[3, :3])
            paths.append(row['source_prim'])
        review = describe_unresolved_hardware(clouds, paths, group['principal_normal_xy'], hinge)
        result['unresolved_handle_review'] = review
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    return dict(asset_id=entry['asset_id'], scene_id=entry['scene_id'], label=entry['label'],
                status=entry['status'], source_audit=source_audit, assembly_audit=assembly_audit,
                review=review, result_path=str(path),mount_audit=mount_audit,mount_status=result.get('mount_installation',{}).get('status'),side_alignment_audit=side_audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path('datasets/auto_open/vlnverse'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    summary = json.loads((args.output/'summary.json').read_text())
    selection = json.loads((args.output/'selection.json').read_text())
    assert summary['generation_complete'] and summary['attempted'] == selection['total_selected'] == summary['target']
    assert {r['asset_id'] for r in summary['results']} == {r['asset_id'] for r in selection['assets']}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(audit_one, [(r, str(args.root)) for r in summary['results']]))
    unresolved = [r for r in rows if r['review']]
    breakdown = dict(Counter(r['review']['category'] for r in unresolved))
    (args.output/'unresolved_handles.json').write_text(json.dumps(unresolved, indent=2, ensure_ascii=False)+'\n')
    with (args.output/'unresolved_handles.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['asset_id', 'label', 'category', 'explanation_zh', 'evidence', 'result_path'])
        writer.writeheader()
        for row in unresolved:
            review = row['review']
            writer.writerow(dict(asset_id=row['asset_id'], label=row['label'], category=review['category'],
                                 explanation_zh=review['explanation_zh'], evidence=json.dumps(review['evidence'], ensure_ascii=False),
                                 result_path=row['result_path']))
    generated = [r for r in rows if r['assembly_audit']]
    validation = dict(target_set_exactly_matches=True, attempted=len(rows),
                      source_geometry_audits_passed=len(rows), assembly_geometry_audits_passed=len(generated),
                      max_source_world_vertex_error_m=max(r['source_audit']['max_world_vertex_error_m'] for r in rows),
                      max_candidate_world_vertex_error_m=max(r['assembly_audit']['max_world_vertex_error_m'] for r in generated),
                      unresolved=len(unresolved), unresolved_breakdown=breakdown,
                      confirmed_absent_handles=0, confirmed_leaf_handle_merged_meshes=0,
                      physics_executed=False, robot_workflow_changed=False, runtime_registry_modified=False)
    validation['side_alignments_verified']=sum(r['side_alignment_audit'] is not None for r in rows)
    validation['max_aligned_shaft_offset_m']=max((r['side_alignment_audit']['measured_shaft_axis_offset_after_m'] or 0. for r in rows if r['side_alignment_audit']),default=0.)
    validation['mount_installation_counts']=dict(Counter(r['mount_status'] for r in rows))
    validation['authorized_mount_translations_verified']=sum(r['mount_audit'] is not None for r in rows)
    validation['max_unauthorized_geometry_change_m']=max((r['mount_audit']['max_authorized_transform_error_m'] for r in rows if r['mount_audit']),default=0.)
    validation['max_nonhandle_displacement_m']=max((r['mount_audit']['max_nonhandle_displacement_m'] for r in rows if r['mount_audit']),default=0.)
    (args.output/'validation.json').write_text(json.dumps(validation, indent=2)+'\n')
    summary['unresolved_breakdown'] = breakdown
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    files = ['gr00t/rl/scripts/generate_vlnverse_selected_mechanisms.py', 'gr00t/rl/scripts/audit_vlnverse_mechanism_candidates.py']
    files += [str(p) for p in Path('gr00t/rl/vlnverse_doors').glob('*.py')]
    hashes = dict(source_csv_sha256=selection['source_csv_sha256'], code={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files})
    (args.output/'input_sha256.json').write_text(json.dumps(hashes, indent=2)+'\n')
    print(json.dumps(validation, indent=2))


if __name__ == '__main__':
    main()
