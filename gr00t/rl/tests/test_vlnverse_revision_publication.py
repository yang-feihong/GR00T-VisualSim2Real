"""Appending and rolling back must preserve later accepted asset changes."""
import copy
import json
from pathlib import Path

import pytest

from gr00t.rl.vlnverse_doors.revision_publication import (
    require_revision_preserved,rollback,sha,verify_physics_dependencies,verify_candidate_inputs)


def test_candidate_input_identity_and_snapshot_are_bound_to_accepted_hash(tmp_path):
    candidate=tmp_path/'candidate.json'
    basis=[[1,0,0],[0,1,0],[0,0,1]]
    candidate.write_text(json.dumps({'initial_clearance':{'basis':basis}}))
    record=dict(asset_id='scene:door',scene_id='scene',native_candidate_result=str(candidate),
                native_candidate_sha256=sha(candidate))
    result=verify_candidate_inputs([record],{'scene:door':{'basis':basis}},tmp_path/'snapshots')
    snapshot=tmp_path/'snapshots/scene/door.json'
    assert result['dependencies']=={str(candidate):record['native_candidate_sha256']}
    assert result['snapshots']=={str(snapshot):record['native_candidate_sha256']}
    assert snapshot.read_bytes()==candidate.read_bytes()
    candidate.write_text(json.dumps({'initial_clearance':{'basis':basis},'later_change':True}))
    with pytest.raises(ValueError,match='candidate input changed'):
        verify_candidate_inputs([record],{},tmp_path/'snapshots')


def test_candidate_basis_must_match_measured_clearance_envelope(tmp_path):
    candidate=tmp_path/'candidate.json'
    candidate.write_text(json.dumps({'initial_clearance':{'basis':[[1,0,0],[0,1,0],[0,0,1]]}}))
    record=dict(asset_id='scene:door',scene_id='scene',native_candidate_result=str(candidate),
                native_candidate_sha256=sha(candidate))
    with pytest.raises(ValueError,match='candidate basis'):
        verify_candidate_inputs([record],{'scene:door':{'basis':[[0,1,0],[1,0,0],[0,0,1]]}},tmp_path/'snapshots')


def test_physx_identity_requires_all_current_composed_dependencies():
    expected={'canonical.usdc':'root','clearance.usda':'normal',
              'background_kinematic_clearance.usda':'kinematic','limits.usda':'limits'}
    verify_physics_dependencies({'scene_dependencies':expected},expected)
    stale=dict(expected,**{'background_kinematic_clearance.usda':'old'})
    with pytest.raises(ValueError,match='dependency identity'):
        verify_physics_dependencies({'scene_dependencies':stale},expected)
    with pytest.raises(ValueError,match='dependency identity'):
        verify_physics_dependencies({},expected)


def test_legacy_rebuild_cannot_erase_later_clearance_or_angles():
    old=dict(asset_revision={'release_id':'accepted'},doorways=[
        dict(asset_id='door',max_open_angle_deg=127.4,opening_clearance_revision='accepted',
             opening_clearance={'rule':'50mm'},geometric_opening_limit={'bound':128.})])
    require_revision_preserved(old,copy.deepcopy(old))
    lost=copy.deepcopy(old);lost.pop('asset_revision')
    with pytest.raises(ValueError,match='revision would be lost'):
        require_revision_preserved(old,lost)
    lost=copy.deepcopy(old);lost['doorways'][0]['max_open_angle_deg']=90.
    with pytest.raises(ValueError,match='would be overwritten'):
        require_revision_preserved(old,lost)
    require_revision_preserved({'doorways':[]},{'doorways':[]})


def test_rollback_preflights_every_scene_before_any_mutation(tmp_path):
    release=tmp_path/'release';release.mkdir()
    source=tmp_path/'assets';source.mkdir()
    checks=[]
    for scene in ('a','b'):
        current=source/scene;current.mkdir()
        backup=release/scene;backup.mkdir()
        (current/'start_result_navigation.usd').write_bytes(b'new')
        (backup/'original_source.usd').write_bytes(b'old')
        checks.append(dict(scene_id=scene,before_sha256=sha(backup/'original_source.usd'),
                           after_sha256=sha(current/'start_result_navigation.usd'),
                           semantics_output_files={}))
    (release/'prepublication_validation.json').write_text(json.dumps({'scenes':checks}))
    (release/'publication_transaction.json').write_text(json.dumps(
        dict(scenes_started=['a','b'],catalog_replaced=False,status='committed')))
    # 'b' would otherwise be restored first, before discovering later edits in 'a'.
    (source/'a/start_result_navigation.usd').write_bytes(b'later accepted edit')
    with pytest.raises(ValueError,match='later changes'):
        rollback(release,source)
    assert (source/'b/start_result_navigation.usd').read_bytes()==b'new'
    assert (source/'a/start_result_navigation.usd').read_bytes()==b'later accepted edit'
