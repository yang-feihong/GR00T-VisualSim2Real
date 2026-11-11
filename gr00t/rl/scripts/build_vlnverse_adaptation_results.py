"""Build an auditable per-asset result ledger over the complete source inventory."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

from gr00t.rl.vlnverse_doors.adaptation_results import asset_result,summarize


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse'))
    parser.add_argument('--canonical',type=Path,default=Path('datasets/auto_open/canonical'))
    parser.add_argument('--expected_assets',type=int,default=2232)
    parser.add_argument('--expected_scenes',type=int,default=262)
    args=parser.parse_args();root=args.root;inputs={}
    def read(path):
        for attempt in range(10):
            raw=path.read_bytes()
            try:value=json.loads(raw);break
            except json.JSONDecodeError:
                if attempt==9:raise
                time.sleep(.02)
        inputs[str(path)]=hashlib.sha256(raw).hexdigest()
        return value
    inventory=[]
    scene_paths=sorted((root/'all_assets_v2/scenes').glob('*.json'))
    for path in scene_paths:inventory.extend(read(path)['assets'])
    if len(inventory)!=args.expected_assets or len(scene_paths)!=args.expected_scenes:
        raise ValueError('Source inventory does not cover the requested scene/asset counts')
    scopes={r['asset_id']:r for r in read(root/'all_assets_v2/single_leaf_scope.json')['assets']}
    if {r['asset_id'] for r in inventory}!=set(scopes):raise ValueError('Scope and inventory asset sets differ')
    bindings={b['asset_id']:b for b in read(Path('gr00t/rl/config/vlnverse/native_bindings.json'))['bindings']}
    catalog=read(Path('gr00t/rl/config/vlnverse/doorways.json'))['doorways']
    tasks={(r['scene_id'],r['source_prim']):r.get('task_environment') for r in catalog}
    bulk_tasks={}
    for path in sorted((root/'batch_interior_evidence').glob('kujiale*.json')):
        for row in read(path)['assets']:
            bulk_tasks[row['asset_id']]=dict(classification=row['classification'],reason=row['reason'],evidence_path=str(path),
                robot_spawn_connectivity_validated=False,asset_adaptation_affected=False)
    probes={};transfers={}
    for path in sorted((root/'native_handle_binding_transfer').glob('kujiale*.json')):
        transfer=read(path)
        if transfer.get('generated_probe_usd'):
            transfers[transfer['asset_id']]=dict(evidence_path=str(path),generated_probe_usd=transfer['generated_probe_usd'],
                transfer_mode=transfer['transfer_mode'],handle_max_vertex_error_m=transfer['max_vertex_error_m'],
                saved_initial_geometry_audit=transfer['generated_probe']['saved_initial_geometry_audit'])
    probe_paths=list((root/'native_articulation').glob('*physics_probe.json'))+list((root/'native_handle_binding_transfer/probes').glob('*/*physics_probe.json'))
    for path in sorted(probe_paths):
        probe=read(path)
        if 'asset_id' not in probe:continue
        probes.setdefault(probe['asset_id'],[]).append(dict(path=str(path),
            physics_probe_status=probe.get('physics_probe_status'),mode=probe.get('probe_mode','hinge_handle'),
            initial_geometry_audit=probe.get('initial_geometry_audit'),
            maximum_supported_opening_angle_verified=probe.get('maximum_supported_opening_angle_verified',False)))
    withdrawn_path=root/'withdrawn_workflow_experiments_20261109/historical_runs.json'
    withdrawn={r['metadata'] for r in read(withdrawn_path)['runs']} if withdrawn_path.exists() else set()
    trials={};acceptances={}
    for path in sorted(args.canonical.glob('*/logs/rank*-control/seed_*/metadata.json')):
        # Scan metadata only. Do not infer native successes from old generated
        # Doorman/subset-CAD episodes in the same scenes.
        metadata=json.loads(path.read_text())
        doorway=metadata.get('scene',{}).get('vlnverse_doorway') or {}
        asset_id=doorway.get('native_geometry_asset_id')
        if not asset_id:continue
        read(path)
        dataset=path.parents[3];report=dataset/'acceptance_report.json'
        if str(report) not in acceptances:
            acceptances[str(report)]=read(report)['episodes'] if report.exists() else []
        accepted=next((e.get('accepted') for e in acceptances[str(report)] if e.get('seed')==metadata['seed']),None)
        trials.setdefault(asset_id,[]).append(dict(metadata_path=str(path),dataset=str(dataset),
            seed=metadata['seed'],motion=doorway.get('task_motion'),
            terminal_success=metadata.get('success'),strictly_accepted=accepted,
            withdrawn_experiment=str(path) in withdrawn,
            failure_stage=metadata.get('failure_stage'),failure_reason=metadata.get('failure_reason'),
            root_cause_status='not_yet_verified',finite_search_failure_is_not_impossibility=True))
    hinge_summary_path=root/'batch_hinge_probes/summary.json'
    hinge_rows={r['asset_id']:r for r in read(hinge_summary_path)['results']} if hinge_summary_path.exists() else {}
    handle_summary=root/'batch_handle_bindings/summary.json'
    handle_rows={r['asset_id']:r for r in read(handle_summary)['results']} if handle_summary.exists() else {}
    mechanism_summary=root/'batch_handle_bindings/physics/summary.json'
    mechanism_rows={r['asset_id']:r for r in read(mechanism_summary)['results']} if mechanism_summary.exists() else {}
    rows=[]
    for asset in inventory:
        asset_id=asset['asset_id'];scene=asset['scene_id'];name=asset_id.split(':')[1]
        checkpoint_path=root/'source_geometry_v1'/scene/(name+'.json')
        motion_path=root/'frame_motion_evidence'/scene/(name+'.json')
        checkpoint=read(checkpoint_path) if checkpoint_path.exists() else None
        motion=read(motion_path) if motion_path.exists() else None
        row=asset_result(asset,scopes[asset_id],checkpoint,motion,bindings.get(asset_id),
            probes.get(asset_id,()),tasks.get((scene,asset['source_prim'])) or bulk_tasks.get(asset_id),trials.get(asset_id,()),transfers.get(asset_id))
        row['evidence_paths']=dict(inventory=str(root/'all_assets_v2/scenes'/(scene+'.json')),
            source_checkpoint=str(checkpoint_path) if checkpoint else None,
            original_motion=str(motion_path) if motion else None)
        if asset_id in hinge_rows:
            entry=hinge_rows[asset_id]
            row['mechanics']['unlatched_hinge_gate']=entry
            if bindings.get(asset_id) is None and entry['status']=='generated_unlatched_hinge_probe' and not row['mechanics'].get('proposed_binding_transfer'):
                row['mechanics']['status']='hinge_assembly_generated_handle_latch_pending'
            physics=root/'batch_hinge_probes/physics'/(asset_id.replace(':','_')+'.json')
            if physics.exists():
                probe=read(physics)
                row['mechanics']['unlatched_hinge_gate']=dict(entry,physics_status=probe['hinge_motion_probe_status'],physics_result=str(physics))
        if asset_id in handle_rows:
            entry=handle_rows[asset_id]
            row['mechanics']['source_handle_binding_gate']=entry
            if entry['status']=='source_preserving_mechanism_proposal_generated':
                proposal=read(Path(entry['result_path']))
                row['mechanics']['proposed_binding']=proposal['binding']
                row['mechanics']['proposed_binding_geometry_audit']=proposal['saved_geometry_audit']
                row['mechanics']['status']='source_mechanism_proposed_physics_pending'
            if asset_id in mechanism_rows:
                outcome=mechanism_rows[asset_id]
                row['mechanics']['handle_latch_physics_gate']=outcome
                row['mechanics']['status']='source_mechanism_physics_probe_passed_original_motion_pending' if outcome['status']=='passed' else 'source_mechanism_physics_review_pending'
        rows.append(row)
    summary=summarize(rows)
    summary['scenes_with_assets']=summary['scenes']
    summary['scenes']=len(scene_paths)
    summary['generated_unlatched_hinge_assemblies']=sum(r.get('status')=='generated_unlatched_hinge_probe' for r in hinge_rows.values())
    summary['generated_handle_mechanism_proposals']=sum(r.get('status')=='source_preserving_mechanism_proposal_generated' for r in handle_rows.values())
    summary['scenes_without_identified_door_components']=[p.stem for p in scene_paths if not any(r['scene_id']==p.stem for r in rows)]
    output=root/'adaptation_results';output.mkdir(exist_ok=True)
    for scene in (p.stem for p in scene_paths):
        (output/(scene+'.json')).write_text(json.dumps(dict(scene_id=scene,assets=[r for r in rows if r['scene_id']==scene]),indent=2)+'\n')
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (output/'input_sha256.json').write_text(json.dumps(inputs,indent=2)+'\n')
    with (output/'assets.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['asset_id','scene','atlas_page','atlas_label','scope','geometry','mechanics','task_environment','robot_trials','strictly_accepted_trials','pending_requirements','source_prim'])
        for r in rows:
            writer.writerow([r['asset_id'],r['scene_id'],r['source_atlas_page'],r['source_atlas_label'],r['scope_status'],r['geometry_preservation']['status'],r['mechanics']['status'],r['task_environment']['status'],r['robot_workflow']['trial_count'],r['robot_workflow']['strictly_accepted_trials'],';'.join(r['pending_requirements']),r['source_prim']])
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
