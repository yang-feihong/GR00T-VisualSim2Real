"""Account for unique task doors across immutable asset revisions.

Diagnostic controls never count as acceptance. An older successful unchanged
asset is retained rather than replaced by an unsuccessful clearance proposal.
"""
import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from gr00t.rl.scripts.summarize_vlnverse_reference_progress import classify


def assess(entry, bank, physics_name, *, physics_result_path=None,
           required_scene_representation=None, required_environment_origin_m=None):
    path=(Path(physics_result_path) if physics_result_path is not None else
          bank/physics_name/(entry['asset_id'].replace(':','_')+'.json'))
    if not path.is_file():return dict(category='not_yet_measured',candidate_result=entry['result_path'])
    try:
        result=json.loads(path.read_text())
    except json.JSONDecodeError:
        return dict(category='result_write_in_progress',candidate_result=entry['result_path'])
    row=dict(category=classify(result),candidate_result=entry['result_path'],physics_result=str(path),
             failed_checks=[k for k,v in result['checks'].items() if not v],
             metrics=result.get('world_motion_metrics',{}))
    candidate=json.loads(Path(entry['result_path']).read_text())
    context=result.get('scene_context',{})
    context_path=Path(context.get('path','__missing_context__'))
    ordinary=(not candidate.get('diagnostic_only',False)
              and not result.get('diagnostic_only',False)
              and result.get('assembly_result')==entry['result_path'] and result.get('scene_obstacles_included')
              and result.get('diagnostic_blocker_angle_deg') is None
              and not result.get('diagnostic_frame_contacts_disabled')
              and result.get('handle_release_angle_deg') is None
              and result.get('hard_latch_limit') is True and not result.get('sdf_collisions')
              and result.get('contact_offset_override_m') is None
              and result.get('diagnostic_origin_spacing_m') is None
              and result.get('diagnostic_origin_translation_m') is None
              and not result.get('external_forces_every_iteration_override')
              and result.get('solver_position_iterations',0)==0 and result.get('solver_velocity_iterations',0)==0
              and result.get('probe_frames')==3000 and result.get('probe_joint_limit_deg')==90.
              and result.get('opening_torque_before_and_after_press_nm')==2.
              and result.get('fixed_base_verified')
              and context_path.is_file()
              and context.get('sha256')==hashlib.sha256(context_path.read_bytes()).hexdigest()
              and Path(result.get('world_pose_trace',{}).get('path','__missing__')).is_file()
              and result.get('generated_usd_sha256')==hashlib.sha256(Path(candidate['generated_usd']).read_bytes()).hexdigest())
    if required_scene_representation is not None:
        dependencies=context.get('source_scene_dependencies',[])
        ordinary=(ordinary and context.get('representation')==required_scene_representation
                  and context.get('source_properties_preserved') is True
                  and context.get('mandatory_scene_corrections') is True
                  and candidate.get('source_prim') is not None
                  and context.get('excluded_original_door')==candidate['source_prim']
                  and result.get('probe_coordinate_version')==1
                  and bool(dependencies)
                  and all(Path(d['path']).is_file() and d['sha256']==hashlib.sha256(Path(d['path']).read_bytes()).hexdigest() for d in dependencies))
    if required_environment_origin_m is not None:
        ordinary=ordinary and result.get('environment_origin_m')==required_environment_origin_m
    if not ordinary:row['category']='unusable_acceptance_provenance'
    if (row['category']=='reference_motion_passed' and result.get('batch_integrity_validated') is False
            and result['checks'].get('batch_numerically_valid_through_completion') is not True):
        row['category']='unusable_acceptance_provenance'
    return row


def summarize(root, revisions, physics_name):
    manifest=json.loads((root/'summary.json').read_text());entries=manifest['results']
    assets={e['asset_id']:e for e in entries}
    alternatives={key:[] for key in assets}
    for bank in [root]+revisions:
        for entry in json.loads((bank/'summary.json').read_text())['results']:
            if entry['asset_id'] not in assets:raise ValueError('revision_outside_task_scope')
            alternatives[entry['asset_id']].append(assess(entry,bank,physics_name,required_scene_representation=manifest.get('required_scene_representation'),required_environment_origin_m=manifest.get('required_environment_origin_m')))
    rows=[]
    for entry in entries:
        candidates=alternatives[entry['asset_id']]
        passed=[r for r in candidates if r['category']=='reference_motion_passed']
        # Stable precedence: retain the baseline if it passed; otherwise use
        # the first verified passing derivative. IDs never affect this rule.
        measured=[r for r in candidates if r['category'] not in (
            'not_yet_measured','result_write_in_progress','unusable_acceptance_provenance')]
        # A pending proposal must not erase an existing measured failure.
        # Keep it in revisions for follow-up while reporting the newest
        # measured candidate until the proposal produces usable evidence.
        chosen=passed[0] if passed else (measured[-1] if measured else candidates[-1])
        rows.append(dict(asset_id=entry['asset_id'],scene_id=entry['scene_id'],label=entry['label'],
                         selected_result=chosen,category=chosen['category'],revisions=candidates))
    return dict(total_selected=len(rows),generated_at_utc=datetime.now(timezone.utc).isoformat(),
                counts=dict(Counter(r['category'] for r in rows)),results=rows,
                diagnostic_controls_counted=False,per_door_runtime_exceptions=False,required_scene_representation=manifest.get('required_scene_representation'),required_environment_origin_m=manifest.get('required_environment_origin_m'),
                complete_objective=False,all_doors_passed=all(r['category']=='reference_motion_passed' for r in rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--revisions',type=Path,nargs='*',default=[])
    parser.add_argument('--physics-name',default='physics_reach85_v5')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=summarize(args.root,args.revisions,args.physics_name)
    temporary=args.output.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(args.output)
    print(json.dumps({k:v for k,v in result.items() if k!='results'},indent=2))


if __name__=='__main__':main()
