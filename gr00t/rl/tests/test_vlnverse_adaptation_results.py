"""Per-asset reporting must not conflate geometry, mechanics and robot capability."""
import pytest
from gr00t.rl.vlnverse_doors.adaptation_results import asset_result,summarize


def source():
    return dict(asset_id='scene:one',scene_id='scene',source_usd='source.usd',source_prim='/Door',
        source_atlas_page=1,source_atlas_label='D1',geometry_status='mesh_geometry_available')


def test_geometry_and_successful_probe_do_not_prove_complete_adaptation():
    row=asset_result(source(),dict(scope_status='single_leaf'),
        checkpoint=dict(saved_geometry_audit=dict(status='passed')),
        binding=dict(asset_id='scene:one'),probes=[dict(physics_probe_status='passed')])
    assert row['geometry_preservation']['status']=='saved_source_geometry_audit_passed'
    assert not row['mechanics']['complete_adaptation_verified']
    assert not row['opening_direction']['max_supported_angle_verified']
    assert row['robot_workflow']['status']=='not_yet_tested'


def test_finite_search_failure_is_not_an_impossibility_result():
    row=asset_result(source(),dict(scope_status='single_leaf'),
        trials=[dict(strictly_accepted=False,failure_reason='pregrasp_no_reachable_pitch')])
    assert row['robot_workflow']['trial_count']==1
    assert not row['robot_workflow']['physical_impossibility_proven']
    assert row['mechanics']['status']=='pending_body_binding'


def test_missing_room_semantics_is_pending_task_review_not_an_asset_rejection():
    row=asset_result(source(),dict(scope_status='leaf_structure_needs_review'))
    assert row['mechanics']['status']=='pending_structure_review'
    assert row['task_environment']['status']=='pending_interior_connection_verification'
    assert not row['task_environment']['adaptation_failure']


def test_entrance_exclusion_does_not_change_asset_geometry_status():
    row=asset_result(source(),dict(scope_status='single_leaf'),
        checkpoint=dict(saved_geometry_audit=dict(status='passed')),task=dict(classification='exterior'))
    assert row['task_environment']['status']=='excluded_entrance_door'
    assert not row['task_environment']['task_eligible']
    assert row['geometry_preservation']['status']=='saved_source_geometry_audit_passed'


def test_missing_source_preserves_concrete_reference_evidence():
    asset=source();asset.update(geometry_status='no_composed_geometry',evidence=dict(unresolved_scene_references=['file:/missing.usd']))
    row=asset_result(asset,dict(scope_status='missing_source_geometry'))
    assert row['source_geometry']['inventory_evidence']['unresolved_scene_references']==['file:/missing.usd']
    assert row['mechanics']['status']=='requires_missing_source_file'


def test_withdrawn_experimental_success_is_not_current_success():
    row=asset_result(source(),dict(scope_status='single_leaf'),
        trials=[dict(strictly_accepted=True,withdrawn_experiment=True)])
    assert row['robot_workflow']['historical_withdrawn_trials']==1
    assert row['robot_workflow']['strictly_accepted_trials']==0


def test_duplicate_asset_records_fail_instead_of_inflating_coverage():
    row=asset_result(source(),dict(scope_status='single_leaf'))
    with pytest.raises(ValueError,match='Duplicate'):
        summarize([row,row])
