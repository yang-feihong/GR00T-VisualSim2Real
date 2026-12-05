"""Preserve the audited 9200-case study as a compact, version-controlled reference."""
from pathlib import Path
import csv
import json
from gr00t.rl.pick.object_benchmark.cli import BASELINE, write_json
from gr00t.rl.pick.object_benchmark.protocol import source_fingerprint
from gr00t.rl.pick.grasp_size import GRASP_WIDTH_MIN_M, GRASP_WIDTH_MAX_M


REFERENCE_PROTOCOL_ID = 'pick_object_controlled_v1'

def export_reference(study_root):
    if BASELINE.exists():
        raise ValueError("Reference already exists; preserve it and publish supplemental runs through the CLI")
    from gr00t.rl.pick.asset_library import installed_assets
    study_root=Path(study_root)
    data=json.loads((study_root/'controlled_results.json').read_text())
    census={x['asset']:x for x in json.loads((study_root/'natural_pose_census.json').read_text())}
    native={a['name']:a for a in installed_assets()}
    assert data['completed']==9200 and len(data['ranking'])==147
    scores={};samples={}
    for r in data['ranking']:
        name=r['source_asset'];asset=native[name];pose=census[name];indices=pose['systematic_representative_indices']
        scores[name]={'source_asset':name,'protocol_id':REFERENCE_PROTOCOL_ID,'source_fingerprint':source_fingerprint(asset),'native_size_m':asset['size_m'],'native_mass_kg':asset['mass_kg'],'selected_pose_count':len(indices),'planned_trials':r['requested'],'completed_trials':r['completed'],'comfortable_attempts':r['comfortable_grasp_exposures'],'complete_successes':r['complete_success'],'success_rate':r['complete_rate'],'measurement_complete':True,'reference_run':'pick147_controlled_20261109','reference_cases':'trials_20261109.csv'}
        samples[name]={'source_fingerprint':scores[name]['source_fingerprint'],'source_pose_indices':indices,'rotations':[pose['rotations'][i] for i in indices],'candidate_count':pose['natural_stable_pose_count']}
    write_json(BASELINE,{'schema':'pick_object_admission_v1','policy':{'dimension_interval_m':[GRASP_WIDTH_MIN_M,GRASP_WIDTH_MAX_M],'minimum_dimensions_in_interval':2,'minimum_selected_poses':4,'minimum_complete_success_percent':85,'score_denominator':'comfortable actual closure attempts','manual_exclusions':[]},'assets':scores})
    write_json(BASELINE.with_name('pose_samples_20261109.json'),{'protocol_id':REFERENCE_PROTOCOL_ID,'selection_cap':4,'sampling':'directed geometric samples; not exhaustive resting faces or uniform SO3','assets':samples})
    write_json(BASELINE.with_name('protocol.json'),{'protocol_id':REFERENCE_PROTOCOL_ID,'heights_m':[.35,.45,.55,.65],'headings_deg':[0,180,90,270],'orientation_selection':'most-likely geometric candidate, farthest directed normals up to3 with15deg separation, fourth novel unoriented gravity axis with15deg separation','maximum_selected_orientations':4,'native_scale':[1,1,1],'native_mass':True,'no_distractors_or_room_obstacles':True,'preset':'current MIDDLE_PRESET plus30deg wrist','hold_seconds':2,'minimum_actual_gravity_change_deg':20,'terminal_observation_seconds':1,'comfortable_precapture_joint_margin_rad':.15,'source_run':data['scope'],'raw_evidence_root':'datasets/pick/analysis/pick147_controlled_20261109','main_controller':'current gr00t.rl.pick modules; no frozen source dependency','exact_result_reproduction_required':False})
    fields=['seed','asset','pose_group','stable_pose','height','yaw_deg','comfortable_capture_setup','physical_endpoint_verified','observed_outcome','failed_stage','failure','summary_sha256']
    with BASELINE.with_name('trials_20261109.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows({k:r[k] for k in fields} for r in sorted(data['rows'],key=lambda r:r['seed']))
    print('PRESERVED_REFERENCE',len(scores),'objects',len(data['rows']),'trials',flush=True)

if __name__=='__main__':
    import sys
    export_reference(sys.argv[1])
