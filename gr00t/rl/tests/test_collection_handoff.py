from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from gr00t.rl.collection_handoff import handoff_canonical
from gr00t.rl.collection_queue import SeedAllocator


def test_handoff_preserves_original_failure_and_frontier_and_is_idempotent(tmp_path):
    q = SeedAllocator(tmp_path, task='pick_basket', start=100)
    try:
        original = q.claim('retired_gpu')['job']
        q.finish('retired_gpu', original['id'], 1, 'original.log')
        frontier = q.state['next_seed']
        handoff = q.reassign(original['id'], reason='owner stopped by user',
                             owner_stopped=True, eligible_workers=['gpu0', 'gpu1'])
        duplicate = q.reassign(original['id'], reason='same request',
                               owner_stopped=True, eligible_workers=['gpu0', 'gpu1'])
        assert duplicate['created'] is False
        assert duplicate['job']['id'] == handoff['job']['id']
        assert original['state'] == 'failed' and original['log'] == 'original.log'
        assert q.claim('retired_gpu')['state'] == 'stopped'
        # A healthy GPU must finish its own current job before taking a handoff.
        busy = q.claim('gpu1')['job']
        assert busy['seeds'] == original['seeds']
        assert q.claim('gpu1')['state'] == 'unacknowledged'
        assert q.state['next_seed'] == frontier
        q.finish('gpu1', busy['id'], 0, 'recovered.log')
        assert q.claim('gpu0')['job']['seeds'] == list(range(frontier, frontier+len(original['seeds'])))
    finally:
        q.close()


def test_pending_handoff_survives_restart_and_only_one_worker_can_claim(tmp_path):
    q = SeedAllocator(tmp_path, task='pick_external', start=100)
    original = q.claim('old_owner')['job']
    with pytest.raises(ValueError, match='stopped owner'):
        q.reassign(original['id'], reason='not confirmed', owner_stopped=False,
                   eligible_workers=['gpu4'])
    q.reassign(original['id'], reason='confirmed stopped', owner_stopped=True,
               eligible_workers=['gpu4', 'gpu5'])
    assert original['state'] == 'interrupted'
    assert original['state_before_handoff'] == 'running'
    q.close()
    q = SeedAllocator(tmp_path, task='pick_external', start=100)
    try:
        with ThreadPoolExecutor(2) as pool:
            jobs = list(pool.map(lambda w: q.claim(w)['job'], ['gpu4', 'gpu5']))
        assert sum('recovery_of' in j for j in jobs) == 1
        assert set(jobs[0]['seeds']).isdisjoint(jobs[1]['seeds'])
        assert len(q.state['jobs']) == 3
    finally:
        q.close()


def test_completed_job_cannot_be_reassigned_and_stop_blocks_pending(tmp_path):
    q = SeedAllocator(tmp_path, task='pick_basket', start=100)
    try:
        j = q.claim('old')['job'];q.finish('old', j['id'], 0, 'done.log')
        with pytest.raises(ValueError, match='unfinished'):
            q.reassign(j['id'], reason='wrong', owner_stopped=True, eligible_workers=['gpu0'])
        j = q.claim('old')['job']
        q.reassign(j['id'], reason='stopped', owner_stopped=True, eligible_workers=['gpu0'])
        (tmp_path/'STOP').touch()
        assert q.claim('gpu0')['state'] == 'stopped'
    finally:
        q.close()


def test_manifest_reuses_only_exact_task_and_complete_seed_set(tmp_path):
    c = tmp_path/'canonical';c.mkdir()
    (c/'workflow_source.json').write_text('{}')
    report = dict(requested_seeds=[10, 11], total_episodes=2, accepted_episodes=1,
                  exceptions=[], ee_recording_mode='physical')
    (c/'acceptance_report.json').write_text(json.dumps(report))
    m = tmp_path/'manifest.json'
    m.write_text(json.dumps(dict(batches=[dict(task='pick_basket', seeds=[10, 11], canonical=str(c))])))
    assert handoff_canonical(m, 'pick_basket', [11, 10]) == str(c)
    assert handoff_canonical(m, 'pick_basket', [10]) is None
    assert handoff_canonical(m, 'pick_external', [10, 11]) is None
    assert handoff_canonical(tmp_path/'missing', 'pick_basket', [10, 11]) is None
    (c/'simulation_integrity_error.json').write_text('{}')
    with pytest.raises(ValueError, match='incomplete'):
        handoff_canonical(m, 'pick_basket', [10, 11])
