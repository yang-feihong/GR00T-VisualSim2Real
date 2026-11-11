import hashlib
import json
from pathlib import Path

from gr00t.rl.scripts.summarize_vlnverse_adaptation_progress import summarize,assess
from gr00t.rl.vlnverse_doors.probe_validity import REFERENCE_PROTOCOL_VERSION


def bank(folder, passed=True, diagnostic=False):
    folder.mkdir()
    (folder/'physics_reach85_v5').mkdir()
    usd=folder/'asset.usdc';usd.write_bytes(b'fixture')
    pose=folder/'pose.npz';pose.write_bytes(b'fixture')
    context=folder/'scene.npz';context.write_bytes(b'context')
    candidate=folder/'candidate.json';candidate.write_text(json.dumps(dict(generated_usd=str(usd))))
    entry=dict(asset_id='scene:door',scene_id='scene',label='D1',result_path=str(candidate))
    (folder/'summary.json').write_text(json.dumps(dict(results=[entry])))
    result=dict(reference_protocol_version=REFERENCE_PROTOCOL_VERSION,
                checks=dict(finite=True,joint_excursions_numerically_valid=True,complete_probe=True,
                            reference_angle_reached=passed),fixed_base_verified=True,
                assembly_result=str(candidate),scene_obstacles_included=True,
                diagnostic_frame_contacts_disabled=diagnostic,
                world_pose_trace=dict(path=str(pose)),
                scene_context=dict(path=str(context),sha256=hashlib.sha256(context.read_bytes()).hexdigest()),
                generated_usd_sha256=hashlib.sha256(usd.read_bytes()).hexdigest(),
                probe_frames=3000,probe_joint_limit_deg=90.,opening_torque_before_and_after_press_nm=2.)
    (folder/'physics_reach85_v5/scene_door.json').write_text(json.dumps(result))
    return entry


def test_revisions_count_unique_doors_and_keep_passing_baseline(tmp_path):
    root=tmp_path/'base';entry=bank(root);revision=tmp_path/'revision';bank(revision)
    result=summarize(root,[revision],'physics_reach85_v5')
    assert result['total_selected']==1
    assert result['counts']=={'reference_motion_passed':1}
    assert result['results'][0]['selected_result']['candidate_result']==entry['result_path']


def test_passing_clearance_revision_can_replace_failing_baseline(tmp_path):
    root=tmp_path/'base';bank(root,passed=False);revision=tmp_path/'revision';entry=bank(revision)
    result=summarize(root,[revision],'physics_reach85_v5')
    assert result['counts']=={'reference_motion_passed':1}
    assert result['results'][0]['selected_result']['candidate_result']==entry['result_path']


def test_pending_proposal_keeps_existing_measured_failure_visible(tmp_path):
    root=tmp_path/'base';entry=bank(root,passed=False)
    revision=tmp_path/'revision';bank(revision)
    (revision/'physics_reach85_v5/scene_door.json').unlink()
    result=summarize(root,[revision],'physics_reach85_v5')
    assert result['counts']=={'reference_angle_not_yet_reached':1}
    assert result['results'][0]['selected_result']['candidate_result']==entry['result_path']
    assert result['results'][0]['revisions'][-1]['category']=='not_yet_measured'


def test_removed_frame_control_never_counts_as_acceptance(tmp_path):
    root=tmp_path/'base';bank(root,passed=False);revision=tmp_path/'revision';bank(revision,diagnostic=True)
    result=summarize(root,[revision],'physics_reach85_v5')
    assert result['counts'].get('reference_motion_passed',0)==0
    assert not result['all_doors_passed']


def test_changed_scene_context_invalidates_saved_acceptance(tmp_path):
    root=tmp_path/'base';bank(root);(root/'scene.npz').write_bytes(b'changed')
    result=summarize(root,[],'physics_reach85_v5')
    assert result['counts']=={'unusable_acceptance_provenance':1}


def test_diagnostic_candidate_bank_cannot_be_promoted_as_acceptance(tmp_path):
    root=tmp_path/'base';entry=bank(root)
    path=Path(entry['result_path']);candidate=json.loads(path.read_text());candidate['diagnostic_only']=True
    path.write_text(json.dumps(candidate))
    assert summarize(root,[],'physics_reach85_v5')['counts']=={'unusable_acceptance_provenance':1}


def test_diagnostic_probe_manifest_cannot_be_promoted_for_normal_candidate(tmp_path):
    root=tmp_path/'base';bank(root)
    path=root/'physics_reach85_v5/scene_door.json';probe=json.loads(path.read_text())
    probe['diagnostic_only']=True
    path.write_text(json.dumps(probe))
    assert summarize(root,[],'physics_reach85_v5')['counts']=={'unusable_acceptance_provenance':1}


def test_origin_layout_diagnostic_cannot_count_as_acceptance(tmp_path):
    root=tmp_path/'base';bank(root)
    path=root/'physics_reach85_v5/scene_door.json';probe=json.loads(path.read_text())
    probe['diagnostic_origin_spacing_m']=0.
    path.write_text(json.dumps(probe))
    assert summarize(root,[],'physics_reach85_v5')['counts']=={'unusable_acceptance_provenance':1}


def test_translated_origin_control_cannot_count_without_spacing_marker(tmp_path):
    root=tmp_path/'base';bank(root)
    path=root/'physics_reach85_v5/scene_door.json';probe=json.loads(path.read_text())
    probe['diagnostic_origin_translation_m']=[-1160.,-240.,0.]
    path.write_text(json.dumps(probe))
    assert summarize(root,[],'physics_reach85_v5')['counts']=={'unusable_acceptance_provenance':1}


def test_legacy_pass_from_numerically_invalid_batch_requires_prefix_proof(tmp_path):
    root=tmp_path/'base';bank(root);path=root/'physics_reach85_v5/scene_door.json'
    probe=json.loads(path.read_text());probe['batch_integrity_validated']=False
    path.write_text(json.dumps(probe))
    assert summarize(root,[],'physics_reach85_v5')['counts']=={'unusable_acceptance_provenance':1}
    probe['checks']['batch_numerically_valid_through_completion']=True
    path.write_text(json.dumps(probe))
    assert summarize(root,[],'physics_reach85_v5')['counts']=={'reference_motion_passed':1}


def test_separate_retest_artifact_still_requires_matching_asset_provenance(tmp_path):
    root=tmp_path/'base';entry=bank(root);original=root/'physics_reach85_v5/scene_door.json'
    retest=tmp_path/'retest.json';retest.write_bytes(original.read_bytes())
    assert assess(entry,root,'unused',physics_result_path=retest)['category']=='reference_motion_passed'
    probe=json.loads(retest.read_text());probe['assembly_result']='another_candidate.json';retest.write_text(json.dumps(probe))
    assert assess(entry,root,'unused',physics_result_path=retest)['category']=='unusable_acceptance_provenance'


def source_reference_fixture(folder):
    entry=bank(folder)
    manifest=json.loads((folder/'summary.json').read_text())
    manifest.update(required_scene_representation='direct_corrected_original_scene_reference',
                    required_environment_origin_m=[-1160.,-240.,0.])
    (folder/'summary.json').write_text(json.dumps(manifest))
    candidate=Path(entry['result_path']);r=json.loads(candidate.read_text());r['source_prim']='/Root/door';candidate.write_text(json.dumps(r))
    path=folder/'physics_reach85_v5/scene_door.json';result=json.loads(path.read_text())
    dependency=folder/'child.usdc';dependency.write_bytes(b'original source collision geometry')
    result['scene_context'].update(representation=manifest['required_scene_representation'],
        source_properties_preserved=True,mandatory_scene_corrections=True,excluded_original_door='/Root/door',
        source_scene_dependencies=[dict(path=str(dependency),sha256=hashlib.sha256(dependency.read_bytes()).hexdigest())])
    result.update(probe_coordinate_version=1,environment_origin_m=[-1160.,-240.,0.])
    path.write_text(json.dumps(result))
    return path, dependency


def test_original_scene_requirement_rejects_cached_triangle_result(tmp_path):
    root=tmp_path/'bank';bank(root)
    manifest=json.loads((root/'summary.json').read_text());manifest['required_scene_representation']='direct_corrected_original_scene_reference'
    (root/'summary.json').write_text(json.dumps(manifest))
    assert summarize(root,[],'physics_reach85_v5')['counts']=={'unusable_acceptance_provenance':1}


def test_original_scene_reference_acceptance_with_matching_dependencies(tmp_path):
    root=tmp_path/'bank';source_reference_fixture(root)
    assert summarize(root,[],'physics_reach85_v5')['counts']=={'reference_motion_passed':1}


def test_changed_referenced_source_layer_invalidates_acceptance(tmp_path):
    root=tmp_path/'bank';_,dependency=source_reference_fixture(root)
    dependency.write_bytes(b'changed original collision geometry')
    assert summarize(root,[],'physics_reach85_v5')['counts']=={'unusable_acceptance_provenance':1}


def test_wrong_environment_origin_invalidates_acceptance(tmp_path):
    root=tmp_path/'bank';path,_=source_reference_fixture(root)
    result=json.loads(path.read_text());result['environment_origin_m']=[0.,0.,0.];path.write_text(json.dumps(result))
    assert summarize(root,[],'physics_reach85_v5')['counts']=={'unusable_acceptance_provenance':1}
