"""Startup recovery preserves canonical data and the original allocation."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from gr00t.rl.collection_recovery import initialization_retry_plan


def fault(tmp_path, *, phase='initialization', reason='rank_stalled', token=None):
    p = tmp_path / 'data/work/attempt/pending/logs/rank0.watchdog_error.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(phase=phase, reason=reason, progress_token=token)))
    return 'see ' + str(p.with_name('rank0.console.log'))


def canonical(tmp_path, name='run', seeds=(10, 11)):
    p = tmp_path / f'data/canonical/auto_open_pick_basket_v1_seeds10-11_{name}'
    p.mkdir(parents=True)
    (p / 'acceptance_report.json').write_text(json.dumps(dict(
        requested_seeds=seeds, total_episodes=len(seeds), exceptions=[])))
    (p / 'workflow_source.json').write_text('{}')
    return p


def test_replay_retry_reuses_exact_completed_physics(tmp_path):
    text = fault(tmp_path)
    p = canonical(tmp_path)
    assert initialization_retry_plan(text, [10, 11], 'pick_basket')['reuse_canonical'] == str(p)
    assert (p / 'acceptance_report.json').is_file()


def test_actual_door_launcher_name_reuses_recorded_physics(tmp_path):
    text = fault(tmp_path)
    p = canonical(tmp_path).rename(tmp_path / 'data/canonical/auto_open_v1_seeds10-11_vlnverse_pull_canonical_run')
    # Another attempt must not make this attempt's explicit provenance ambiguous.
    canonical(tmp_path, name='another_history')
    text = f'AutoOpen none phase completed: {p}/manifest.json\n' + text
    assert initialization_retry_plan(text, [10, 11], 'door')['reuse_canonical'] == str(p)


def test_actual_launcher_name_is_found_without_completion_line(tmp_path):
    text = fault(tmp_path)
    p = canonical(tmp_path).rename(tmp_path / 'data/canonical/auto_open_v1_seeds10-11_pick_basket_canonical_run')
    assert initialization_retry_plan(text, [10, 11], 'pick_basket')['reuse_canonical'] == str(p)


@pytest.mark.parametrize('phase,reason,token', [
    ('execution', 'rank_stalled', ['episode_step', [12]]),
    ('cleanup', 'rank_stalled', None),
    ('initialization', 'fatal_gpu_error', None),
])
def test_task_and_gpu_failures_are_not_automatically_retried(tmp_path, phase, reason, token):
    p = canonical(tmp_path)
    assert initialization_retry_plan(fault(tmp_path, phase=phase, reason=reason, token=token),
                                     [10, 11], 'pick_basket') is None
    assert p.exists()


def test_ambiguous_or_mismatched_physics_is_not_reused(tmp_path):
    text = fault(tmp_path)
    canonical(tmp_path, seeds=(12, 13))
    assert initialization_retry_plan(text, [10, 11], 'pick_basket') is None
    canonical(tmp_path, name='valid')
    canonical(tmp_path, name='also_valid')
    assert initialization_retry_plan(text, [10, 11], 'pick_basket') is None


def test_retries_are_bounded_and_do_not_allocate_replacement_seeds(tmp_path):
    launcher = tmp_path / 'workflow.sh'
    startup = tmp_path / 'data/canonical/attempt/logs'
    startup.mkdir(parents=True)
    watchdog = startup / 'rank0.watchdog_error.json'
    watchdog.write_text(json.dumps(dict(reason='rank_stalled', phase='initialization',
                                       progress_token=None)))
    launcher.write_text(f'echo attempt >> "{tmp_path}/attempts"\n'
                        f'echo "initialization watchdog timeout; see {startup}/rank0.console.log"\n'
                        'exit 1\n')
    env = dict(os.environ, AUTO_OPEN_INITIALIZATION_RETRIES='1')
    for key in ['EPISODE_SEEDS', 'DEBUG_SEEDS', 'AUTO_OPEN_LAUNCH_LEASE',
                'AUTO_OPEN_QUEUE_MANAGER_PID']:
        env.pop(key, None)
    result = subprocess.run([
        sys.executable, '-m', 'gr00t.rl.collection_queue', 'manager', '--root',
        str(tmp_path / 'queue'), '--task', 'pick_basket', '--start', '10', '--end', '59',
        '--batch-size', '50', '--gpus', '0', '--launcher', str(launcher),
    ], env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 1, result.stdout + result.stderr
    assert len((tmp_path / 'attempts').read_text().splitlines()) == 2
    jobs = json.loads((tmp_path / 'queue/queue.json').read_text())['jobs']
    assert len(jobs) == 1 and jobs[0]['seeds'] == list(range(10, 60))
    assert jobs[0]['state'] == 'failed'
    records = list((tmp_path / 'queue/gpu0').glob('*.recovery.json'))
    assert len(json.loads(records[0].read_text())['attempts']) == 2


def test_retry_success_reuses_canonical_and_finishes_same_job(tmp_path):
    seeds=list(range(10,60))
    p=tmp_path/'data/canonical/auto_open_pick_basket_v1_seeds10-59_run'
    p.mkdir(parents=True)
    report=json.dumps(dict(requested_seeds=seeds,total_episodes=50,exceptions=[]))
    (p/'acceptance_report.json').write_text(report)
    (p/'workflow_source.json').write_text('{}')
    text=fault(tmp_path)
    launcher=tmp_path/'workflow.sh'
    launcher.write_text(f'echo attempt >> "{tmp_path}/attempts"\n'
                       f'if [ "${{REUSE_CANONICAL_ROOT:-}}" = "{p}" ]; then exit 0; fi\n'
                       f'echo "initialization watchdog timeout; {text}"\nexit 1\n')
    env=dict(os.environ,AUTO_OPEN_INITIALIZATION_RETRIES='1')
    for key in ['EPISODE_SEEDS','DEBUG_SEEDS','AUTO_OPEN_LAUNCH_LEASE','AUTO_OPEN_QUEUE_MANAGER_PID']:
        env.pop(key,None)
    result=subprocess.run([sys.executable,'-m','gr00t.rl.collection_queue','manager',
        '--root',str(tmp_path/'queue'),'--task','pick_basket','--start','10','--end','59',
        '--batch-size','50','--gpus','0','--launcher',str(launcher)],env=env,capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stdout+result.stderr
    jobs=json.loads((tmp_path/'queue/queue.json').read_text())['jobs']
    assert len(jobs)==1 and jobs[0]['state']=='complete' and jobs[0]['seeds']==seeds
    assert len((tmp_path/'attempts').read_text().splitlines())==2
    assert (p/'acceptance_report.json').read_text()==report


@pytest.mark.parametrize('phase,token,retry',[
    ('initialization',None,True),('execution',['episode_step',[50]],False)])
def test_native_crash_is_retried_only_before_work_progress(tmp_path,phase,token,retry):
    p=tmp_path/'data/canonical/attempt/logs/rank0.console.log'
    p.parent.mkdir(parents=True);p.write_text('[Fatal] [carb] Kit extension startup crash')
    (p.parent.parent/'rank_health.json').write_text(json.dumps(dict(ranks={'0':dict(phase=phase,progress_token=token)})))
    result=initialization_retry_plan(f'rank=0 gpu=0 exit=-11; see {p}',[10,11],'pick_basket')
    assert (result is not None)==retry
