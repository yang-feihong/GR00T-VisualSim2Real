"""Account for every selected door without interpreting timeouts as impossibility."""
import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from gr00t.rl.vlnverse_doors.probe_validity import REFERENCE_PROTOCOL_VERSION


def classify(result):
    if result.get('reference_protocol_version')!=REFERENCE_PROTOCOL_VERSION:
        return 'obsolete_or_missing_protocol'
    # A neighbour's numerical failure can interrupt the batch before this
    # door's handle has even been pressed. The supervisor retries smaller
    # batches; partial traces must not be reported as mechanism failures.
    bad={name for name,passed in result['checks'].items() if not passed}
    if (not result.get('checks',{}).get('finite') or not result.get('checks',{}).get('joint_excursions_numerically_valid')
            or result.get('checks',{}).get('batch_numerically_valid_through_completion') is False):
        return 'numerical_error_needs_repair'
    if not result.get('checks',{}).get('complete_probe'):
        return 'interrupted_probe_awaiting_retest'
    if not result.get('fixed_base_verified') or any(name in bad for name in (
            'world_pose_trace_valid','fixed_anchor_position','fixed_anchor_rotation',
            'fixed_anchor_at_expected_position','panel_hinge_position','panel_stays_vertical','world_angle_matches_joint')):
        return 'anchor_or_rigid_constraint_error'
    if not bad:return 'reference_motion_passed'
    if any(name in bad for name in ('hinge_stays_within_limits','handle_stays_within_limits','locked_hinge_within_half_degree')):
        return 'joint_limit_or_locked_stage_error'
    if any(name in bad for name in ('handle_reaches_thirty_degrees','latch_released_after_press','retraction_at_least_twenty_mm')):
        return 'handle_or_latch_response_needs_review'
    metrics=result.get('world_motion_metrics',{})
    if not result['checks'].get('reference_angle_reached',False):
        return 'reference_angle_not_yet_reached'
    return 'limited_motion_needs_actual_contact_evidence'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--physics-output',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--scan-results',action='store_true',help='Include saved per-door results while a supervisor is still finishing a recursive batch')
    a=p.parse_args();physics=a.physics_output or a.root/'physics_with_scene';dest=a.output or a.root/'reference_progress.json'
    entries=json.loads((a.root/'summary.json').read_text())['results']
    probes={r['asset_id']:r for r in json.loads((physics/'summary.json').read_text())['results']}
    if a.scan_results:
        for entry in entries:
            path=physics/(entry['asset_id'].replace(':','_')+'.json')
            if not path.is_file():continue
            try:r=json.loads(path.read_text())
            except json.JSONDecodeError:continue
            if (r.get('reference_protocol_version')==REFERENCE_PROTOCOL_VERSION
                    and r.get('asset_id')==entry['asset_id'] and r.get('assembly_result')==entry['result_path']
                    and Path(r.get('world_pose_trace',{}).get('path','__missing_pose__')).is_file()):
                probes[entry['asset_id']]=dict(asset_id=entry['asset_id'],result_path=str(path),status=r['mechanism_probe_status'])
    rows=[]
    for e in entries:
        row={k:e[k] for k in ('asset_id','scene_id','label')};row['candidate_result']=e['result_path']
        probe=probes.get(e['asset_id'])
        if not probe:row['category']='not_yet_measured'
        elif not probe.get('result_path'):row.update(category='worker_error_needs_repair',worker=probe)
        else:
            r=json.loads(Path(probe['result_path']).read_text());row.update(category=classify(r),physics_result=probe['result_path'],
                failed_checks=[k for k,v in r['checks'].items() if not v],world_motion_metrics=r.get('world_motion_metrics',{}))
        rows.append(row)
    counts=dict(Counter(r['category'] for r in rows))
    pending_categories={'not_yet_measured','interrupted_probe_awaiting_retest',
                        'worker_error_needs_repair','numerical_error_needs_repair','obsolete_or_missing_protocol'}
    summary=dict(total_selected=len(rows),measured=len(probes),reference_protocol_version=REFERENCE_PROTOCOL_VERSION,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        completed_results=sum(r['category'] not in pending_categories for r in rows),
        counts=counts,physical_impossibility_inferred_from_probe=False,per_door_runtime_exceptions=False,
        complete_objective=False,all_doors_passed=counts.get('reference_motion_passed',0)==len(rows),results=rows)
    temporary=dest.with_suffix('.tmp');temporary.write_text(json.dumps(summary,indent=2)+'\n');temporary.replace(dest)
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},indent=2))


if __name__=='__main__':main()
