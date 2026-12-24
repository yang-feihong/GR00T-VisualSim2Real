"""A queue allocation changes code once and preserves reserved allocations."""
import hashlib
import json
import os
import pytest

from gr00t.rl.workflow_handoff import select


def test_verified_boundary_handoff_stops_at_selected_launcher(tmp_path):
    snapshot = tmp_path / 'snapshot'
    launcher = snapshot / 'gr00t/rl/scripts/run_auto_open.sh'
    launcher.parent.mkdir(parents=True)
    launcher.write_text('#!/bin/bash\nexit 0\n')
    (snapshot / '.code_snapshot.json').write_text(json.dumps({'snapshot_commit': 'fixed-version'}))
    policy = tmp_path / 'policy.json'
    policy.write_text(json.dumps(dict(state='ready', gpus=['1'], preserved_allocations=[[0, 1]],
        launcher=str(launcher), snapshot_commit='fixed-version',
        launcher_sha256=hashlib.sha256(launcher.read_bytes()).hexdigest())))
    env = dict(AUTO_OPEN_QUEUE_WORKER='1', GPU_IDS='1', EPISODE_SEEDS='2,3')
    assert select(policy, env, current_launcher=tmp_path/'old.sh') == str(launcher)
    assert select(policy, env, current_launcher=launcher) is None
    assert select(policy, dict(env, EPISODE_SEEDS='1,0')) is None
    assert select(policy, dict(env, GPU_IDS='2')) is None


@pytest.mark.parametrize('refresh', [False, True])
def test_preparing_handoff_ignores_nfs_clock_skew_but_detects_stopped_heartbeat(tmp_path, monkeypatch, refresh):
    snapshot = tmp_path/'snapshot'
    launcher = snapshot/'gr00t/rl/scripts/run_auto_open.sh'
    launcher.parent.mkdir(parents=True); launcher.write_text('exit 0\n')
    (snapshot/'.code_snapshot.json').write_text(json.dumps(dict(snapshot_commit='fixed')))
    config = dict(state='preparing', gpus=['0'], launcher=str(launcher), snapshot_commit='fixed',
                  launcher_sha256=hashlib.sha256(launcher.read_bytes()).hexdigest())
    policy = tmp_path/'policy.json'; policy.write_text(json.dumps(config))
    lease = tmp_path/'lease'; lease.touch(); os.utime(lease, (1000, 1000))
    env = dict(AUTO_OPEN_QUEUE_WORKER='1', GPU_IDS='0', EPISODE_SEEDS='2,3', AUTO_OPEN_LAUNCH_LEASE=str(lease))
    now = [0.]; calls = []
    monkeypatch.setattr('gr00t.rl.workflow_handoff.os.getppid', lambda: 1234)
    monkeypatch.setattr('gr00t.rl.filesystem_lease.time.monotonic', lambda: now[0])
    def wait(seconds):
        calls.append(seconds)
        now[0] += 60 if refresh else 121
        if refresh:
            stamp = 1000-len(calls)
            os.utime(lease, (stamp, stamp))
            if len(calls) == 3:
                policy.write_text(json.dumps(dict(config, state='ready')))
    if refresh:
        assert select(policy, env, wait=wait) == str(launcher)
        assert len(calls) == 3
    else:
        with pytest.raises(RuntimeError, match='lease expired'):
            select(policy, env, wait=wait)
        assert len(calls) == 1
