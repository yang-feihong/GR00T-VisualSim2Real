import json
import pytest
from gr00t.rl.data_collection.prefix_completion import requested_terminal_completion


def episode(root, seed, success, *, terminal='GRASP_HANDLE', index=0):
    path=root/f'shards/episode-seed{seed}/episodes/episode_{index:06d}/manifest.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(seed=seed,status='complete',
        outcome=dict(terminal_success=success,requested_terminal_stage=terminal),
        acceptance=dict(accepted=False,reasons=['missing_traversal_start']))))


def test_prefix_completion_uses_standard_outcome_not_full_acceptance_or_legacy_logs(tmp_path):
    episode(tmp_path,7,True);episode(tmp_path,3,False)
    legacy=tmp_path/'logs/rank0-control/seed_999/metadata.json'
    legacy.parent.mkdir(parents=True);legacy.write_text('{"success":true,"seed":999}')
    report=requested_terminal_completion(tmp_path,'GRASP_HANDLE',[3,7])
    assert report['episodes']==2 and report['completed_terminal_seeds']==[7]
    assert report['not_full_workflow_acceptance']


def test_prefix_report_cannot_silently_claim_zero_of_zero_or_accept_duplicate_episodes(tmp_path):
    with pytest.raises(ValueError,match='coverage'):
        requested_terminal_completion(tmp_path,'GRASP_HANDLE',[7])
    episode(tmp_path,7,True);episode(tmp_path,7,True,index=1)
    with pytest.raises(ValueError,match='Duplicate prefix episode'):
        requested_terminal_completion(tmp_path,'GRASP_HANDLE',[7])


def test_prefix_report_rejects_different_requested_stage(tmp_path):
    episode(tmp_path,7,True,terminal='APPROACH_HANDLE')
    with pytest.raises(ValueError,match='Unexpected requested terminal'):
        requested_terminal_completion(tmp_path,'GRASP_HANDLE',[7])
