"""A queue allocation changes code once and preserves reserved allocations."""
import hashlib
import json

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
