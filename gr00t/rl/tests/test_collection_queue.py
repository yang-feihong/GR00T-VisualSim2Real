"""Seed ownership and independent, complete GPU workflows without simulation."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time

import pytest

from gr00t.rl.collection_queue import SeedAllocator, make_server, request


@pytest.mark.parametrize('mode', ['manager_signal', 'worker_cancelled'])
def test_manual_abort_drains_four_workers_without_retry(tmp_path, mode):
    rank = tmp_path/'rank.py'
    rank.write_text('''import os,signal,time
from pathlib import Path
root=Path(os.environ['STUB_ROOT']);gpu=os.environ['GPU_IDS'];stopped=False
def stop(*args):
 global stopped
 stopped=True
for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,stop)
(root/('ready'+gpu)).touch()
while not stopped:
 if os.environ['STOP_MODE']=='worker_cancelled' and gpu=='0' and len(list(root.glob('ready*')))==4:break
 time.sleep(.02)
time.sleep(.3)
(root/('finalized'+gpu)).touch()
raise SystemExit(130)
''')
    launcher = tmp_path/'workflow.sh'
    launcher.write_text(f'exec {shlex.quote(sys.executable)} {shlex.quote(str(rank))}\n')
    env = dict(os.environ, STUB_ROOT=str(tmp_path), STOP_MODE=mode, COLLECTION_SHUTDOWN_GRACE_S='3')
    for name in ('EPISODE_SEEDS', 'DEBUG_SEEDS', 'AUTO_OPEN_LAUNCH_LEASE', 'AUTO_OPEN_QUEUE_MANAGER_PID'):
        env.pop(name, None)
    with (tmp_path/'console.log').open('w') as log:
        process = subprocess.Popen([sys.executable, '-m', 'gr00t.rl.collection_queue', 'manager',
            '--root', str(tmp_path/'queue'), '--task', 'door', '--start', '1000', '--end', '1191',
            '--gpus', '0,1,2,3', '--launcher', str(launcher)],
            env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic()+15
            while len(list(tmp_path.glob('ready*'))) < 4:
                assert process.poll() is None, (tmp_path/'console.log').read_text()
                assert time.monotonic() < deadline
                time.sleep(.02)
            if mode == 'manager_signal':
                process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=15) == 130, (tmp_path/'console.log').read_text()
            assert len(list(tmp_path.glob('finalized*'))) == 4
            jobs = json.loads((tmp_path/'queue/queue.json').read_text())['jobs']
            assert len(jobs) == 4 and all(job['state'] == 'aborted' for job in jobs)
            assert all(job['termination_reason'] == 'manual_abort' for job in jobs)
            assert not list((tmp_path/'queue').rglob('*.recovery.json'))
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


@pytest.mark.parametrize('task', ['door', 'pick_basket', 'pick_external'])
def test_atomic_claims_are_disjoint_and_survive_restart(tmp_path, task):
    queue = SeedAllocator(tmp_path, task=task, start=1000, end=1416)
    server = make_server(queue)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{server.server_port}'
    try:
        with ThreadPoolExecutor(max_workers=9) as pool:
            allocations = list(pool.map(lambda w: request(url, 'claim', worker=f'gpu{w}'), range(9)))
        jobs = [a['job'] for a in allocations]
        seeds = [s for job in jobs for s in job['seeds']]
        assert sorted(seeds) == list(range(1000, 1417))
        assert sorted(len(job['seeds']) for job in jobs) == [33] + [48] * 8
        assert request(url, 'claim', worker='another_gpu')['state'] == 'drained'
        assert request(url, 'claim', worker=jobs[0]['worker'])['state'] == 'unacknowledged'
        with pytest.raises(ValueError, match='another worker'):
            queue.finish('wrong_owner', jobs[0]['id'], 0, 'log')
        queue.finish(jobs[0]['worker'], jobs[0]['id'], 0, 'log')
    finally:
        server.shutdown()
        server.server_close()
        queue.close()
    recovered = SeedAllocator(tmp_path, task=task, start=1000, end=1416)
    try:
        assert recovered.state['jobs'][jobs[0]['id']]['state'] == 'complete'
        assert recovered.claim('fresh_worker')['state'] == 'drained'
    finally:
        recovered.close()


def test_continuous_allocation_failure_and_stop_do_not_lose_seeds(tmp_path):
    queue = SeedAllocator(tmp_path, task='door', start=3000000)
    try:
        a = queue.claim('slow')['job']
        b = queue.claim('fast')['job']
        queue.finish('fast', b['id'], 1, 'failed.log')
        c = queue.claim('healthy')['job']
        assert a['seeds'] == list(range(3000000, 3000048))
        assert b['seeds'] == list(range(3000048, 3000096))
        assert c['seeds'] == list(range(3000096, 3000144))
        assert queue.state['jobs'][b['id']]['state'] == 'failed'
        (tmp_path / 'STOP').touch()
        assert queue.claim('another')['state'] == 'stopped'
    finally:
        queue.close()


def test_sparse_explicit_seeds_remain_exact(tmp_path):
    queue = SeedAllocator(tmp_path, task='pick_external', start=1, end=100,
                          batch_size=2, seeds=[8, 42, 1])
    try:
        assert queue.claim('gpu0')['job']['seeds'] == [8, 42]
        assert queue.claim('gpu1')['job']['seeds'] == [1]
        assert queue.claim('gpu2')['state'] == 'drained'
    finally:
        queue.close()


def test_migration_respects_existing_jobs_without_leaving_unclaimed_holes(tmp_path):
    queue = SeedAllocator(tmp_path, task='pick_basket', start=3000200, batch_size=50,
                          reserved=[(3000350, 3000399)])
    try:
        jobs = [queue.claim(f'gpu{i}')['job'] for i in range(4)]
        assert [j['seeds'][0] for j in jobs] == [3000200, 3000250, 3000300, 3000400]
        assert all(len(j['seeds']) == 50 for j in jobs)
        assert not any(3000350 <= s <= 3000399 for j in jobs for s in j['seeds'])
    finally:
        queue.close()


@pytest.mark.parametrize('task', ['door', 'pick_basket', 'pick_external'])
def test_fast_gpu_takes_next_forty_eight_before_slow_workflow_finishes(tmp_path, task):
    launcher = tmp_path / 'workflow.sh'
    launcher.write_text('''#!/bin/bash
set -eu
test "$AUTO_OPEN_QUEUE_WORKER" = 1
if [ "$GPU_IDS" = 0 ]; then
    touch "$STUB_ROOT/slow_started"
    sleep 1.5
    touch "$STUB_ROOT/slow_finished"
else
    for i in $(seq 1 500); do
        test -e "$STUB_ROOT/slow_started" && break
        sleep .01
    done
    if ! test -e "$STUB_ROOT/slow_finished"; then
        echo "$SEED_START" >> "$STUB_ROOT/fast_before_slow_finished"
    fi
fi
echo "$AUTO_OPEN_TASK $GPU_IDS $SEED_START $SEED_END $MAX_ENVS_PER_RANK" >> "$STUB_ROOT/finished"
''')
    environment = dict(os.environ, STUB_ROOT=str(tmp_path))
    for key in ['EPISODE_SEEDS', 'DEBUG_SEEDS', 'AUTO_OPEN_LAUNCH_LEASE', 'AUTO_OPEN_QUEUE_MANAGER_PID']:
        environment.pop(key, None)
    result = subprocess.run([
        sys.executable, '-m', 'gr00t.rl.collection_queue', 'manager',
        '--root', str(tmp_path / 'queue'), '--task', task, '--start', '0', '--end', '143',
        '--gpus', '0,1', '--launcher', str(launcher),
    ], env=environment, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len((tmp_path / 'fast_before_slow_finished').read_text().splitlines()) == 2
    jobs = json.loads((tmp_path / 'queue/queue.json').read_text())['jobs']
    assert len(jobs) == 3 and all(j['state'] == 'complete' for j in jobs)
    assert sorted(s for j in jobs for s in j['seeds']) == list(range(144))
    assert all(len(j['seeds']) == 48 and j['task'] == task for j in jobs)


def test_failed_gpu_does_not_cancel_healthy_worker(tmp_path):
    launcher = tmp_path / 'workflow.sh'
    launcher.write_text('''if [ "$GPU_IDS" = 0 ]; then
    touch "$STUB_ROOT/failed_started"
    exit 1
fi
for i in $(seq 1 500); do
    test -e "$STUB_ROOT/failed_started" && exit 0
    sleep .01
done
exit 2
''')
    environment = dict(os.environ, STUB_ROOT=str(tmp_path))
    for key in ['EPISODE_SEEDS', 'DEBUG_SEEDS', 'AUTO_OPEN_LAUNCH_LEASE', 'AUTO_OPEN_QUEUE_MANAGER_PID']:
        environment.pop(key, None)
    result = subprocess.run([
        sys.executable, '-m', 'gr00t.rl.collection_queue', 'manager', '--root', str(tmp_path / 'queue'),
        '--task', 'door', '--start', '0', '--end', '143', '--gpus', '0,1', '--launcher', str(launcher),
    ], env=environment, capture_output=True, text=True, timeout=20)
    assert result.returncode == 1, result.stdout + result.stderr
    jobs = json.loads((tmp_path / 'queue/queue.json').read_text())['jobs']
    assert any(j['worker'] == 'gpu0' and j['state'] == 'failed' for j in jobs)
    assert any(j['worker'] == 'gpu1' and j['state'] == 'complete' for j in jobs)
    assert sorted(s for j in jobs for s in j['seeds']) == list(range(144))


@pytest.mark.parametrize('task', ['door', 'pick_basket', 'pick_external'])
@pytest.mark.parametrize('relative_entry', [False, True])
@pytest.mark.parametrize('mode', ['official', 'online', 'dagger'])
def test_shared_shell_entry_routes_tasks_through_allocator(tmp_path, task, relative_entry, mode):
    if not Path('/workspace/isaaclab').is_dir():
        pytest.skip('Shared shell entry requires its runtime container')
    stub = tmp_path / 'workflow.sh'
    stub.write_text('test "$AUTO_OPEN_QUEUE_WORKER" = 1\n')
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    python = bin_dir / 'python'
    python.write_text('#!/bin/bash\n' +
                      'args=("$@")\nfor ((i=0; i<${#args[@]}; i++)); do\n' +
                      ' if [[ "${args[i]}" = --launcher ]]; then\n' +
                      '  test -f "${args[i+1]}" || exit 99\n' +
                      f'  args[i+1]={shlex.quote(str(stub))}\n fi\n' +
                      'done\n' + f'exec {shlex.quote(sys.executable)} "${{args[@]}}"\n')
    python.chmod(0o755)
    environment = dict(os.environ, PATH=str(bin_dir) + ':' + os.environ['PATH'],
                       AUTO_OPEN_MODE=mode, AUTO_OPEN_TASK=task, GPU_IDS='0,1',
                       SEED_START='1000', SEED_END='1143', AUTO_OPEN_QUEUE_ROOT=str(tmp_path / 'queue'))
    for key in ['EPISODE_SEEDS', 'DEBUG_SEEDS', 'REUSE_CANONICAL_ROOT', 'AUTO_OPEN_QUEUE_WORKER',
                'AUTO_OPEN_LAUNCH_LEASE', 'STOP_AFTER_STAGE', 'AUTO_OPEN_CONTINUOUS', 'AUTO_OPEN_QUEUE_MANAGER_PID']:
        environment.pop(key, None)
    entry = Path(__file__).resolve().parents[1] / 'scripts/run_auto_open.sh'
    cwd = entry.parent if relative_entry else None
    result = subprocess.run(['bash', entry.name if relative_entry else str(entry)], cwd=cwd,
                            env=environment, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    state = json.loads((tmp_path / 'queue/queue.json').read_text())
    assert state['config']['task'] == task
    assert sorted(s for j in state['jobs'] for s in j['seeds']) == list(range(1000, 1144))
    assert all(len(j['seeds']) == (48 if mode == 'official' else 8)
               and j['state'] == 'complete' for j in state['jobs'])


@pytest.mark.parametrize('task,scene', [
    ('door', 'doorman'), ('door', 'vlnverse'), ('door', 'manual'),
    ('pick_basket', 'doorman'), ('pick_external', 'doorman'), ('place_external', 'doorman'),
])
def test_zero_accepted_batch_skips_replay_and_worker_claims_next_batch(tmp_path, task, scene):
    if not Path('/workspace/isaaclab').is_dir():
        pytest.skip('Shared shell entry requires its runtime container')
    entry = Path(__file__).resolve().parents[1] / 'scripts/run_auto_open.sh'
    # Supply completed zero-acceptance physics reports. The real official
    # shell and allocator run; this transport regression needs no simulation.
    launcher = tmp_path / 'completed_canonical.sh'
    launcher.write_text('''set -eu
canonical="$STUB_ROOT/canonical-$SEED_START"
python - "$canonical" <<'PY'
import json,os,sys
from pathlib import Path
root=Path(sys.argv[1]);root.mkdir()
seeds=list(map(int,os.environ['EPISODE_SEEDS'].split(',')))
report=dict(requested_seeds=seeds,total_episodes=len(seeds),accepted_episodes=0,
            episodes=[dict(seed=s,accepted=False) for s in seeds],ee_recording_mode='physical')
(root/'acceptance_report.json').write_text(json.dumps(report))
(root/'workflow_source.json').write_text('{}')
PY
export REUSE_CANONICAL_ROOT="$canonical"
exec bash "$REAL_LAUNCHER"
''')
    environment = dict(os.environ, STUB_ROOT=str(tmp_path), REAL_LAUNCHER=str(entry),
                       AUTO_OPEN_MODE='official', AUTO_OPEN_TASK=task, DOOR_SCENE=scene,
                       DOOR_MOTION='push', EE_RECORDING_MODE='physical',
                       PICK_OPERATION='place_only' if task == 'place_external' else 'pick_only',
                       GR00T_DATASETS_ROOT=str(tmp_path/'datasets'),
                       AUTO_OPEN_DERIVED_CACHE_ROOT=str(tmp_path/'cache'),
                       AUTO_OPEN_PERSISTENT_SCENE='0', AUTO_OPEN_PERSISTENT_DERIVED_CACHE='0')
    for key in ('EPISODE_SEEDS', 'DEBUG_SEEDS', 'REUSE_CANONICAL_ROOT', 'AUTO_OPEN_QUEUE_WORKER',
                'AUTO_OPEN_LAUNCH_LEASE', 'AUTO_OPEN_QUEUE_MANAGER_PID', 'STOP_AFTER_STAGE'):
        environment.pop(key, None)
    result = subprocess.run([
        sys.executable, '-m', 'gr00t.rl.collection_queue', 'manager',
        '--root', str(tmp_path/'queue'), '--task', task, '--start', '0', '--end', '95',
        '--gpus', '0', '--launcher', str(launcher),
    ], env=environment, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout+result.stderr
    jobs = json.loads((tmp_path/'queue/queue.json').read_text())['jobs']
    assert [job['seeds'] for job in jobs] == [list(range(48)), list(range(48, 96))]
    for job in jobs:
        assert job['state'] == 'complete' and job['exit_code'] == 0
        log = Path(job['log']).read_text()
        assert 'camera replay skipped' in log
        assert 'phase 2/2' not in log and 'official release completed' not in log
        canonical = tmp_path/f"canonical-{job['seeds'][0]}"
        assert json.loads((canonical/'acceptance_report.json').read_text())['accepted_episodes'] == 0
    root = tmp_path/'datasets'/('auto_open' if task == 'door' else 'pick')
    assert not list((root/'releases').iterdir())
    assert not list((root/'work').iterdir())


@pytest.mark.parametrize('mode', ['online', 'dagger'])
def test_online_queue_defaults_to_unbounded_eight_seed_claims(tmp_path, mode):
    if not Path('/workspace/isaaclab').is_dir():
        pytest.skip('Shared shell entry requires its runtime container')
    capture = tmp_path / 'arguments.json'
    python = tmp_path / 'python'
    python.write_text('#!/bin/bash\n' +
                      f'exec {shlex.quote(sys.executable)} -c ' +
                      shlex.quote('import json,os,sys; open(os.environ["QUEUE_CAPTURE"],"w").write(json.dumps(sys.argv[1:]))') +
                      ' "$@"\n')
    python.chmod(0o755)
    environment = dict(os.environ, PATH=str(tmp_path)+':'+os.environ['PATH'],
                       AUTO_OPEN_MODE=mode, AUTO_OPEN_TASK='door', DOOR_SCENE='manual',
                       SEED_START='5000', GPU_IDS='0,1', QUEUE_CAPTURE=str(capture))
    for name in ('SEED_END', 'AUTO_OPEN_CONTINUOUS', 'AUTO_OPEN_QUEUE_WORKER',
                 'AUTO_OPEN_QUEUE_BATCH_SIZE', 'AUTO_OPEN_LAUNCH_LEASE',
                 'REUSE_CANONICAL_ROOT', 'MAX_ENVS_PER_RANK'):
        environment.pop(name, None)
    entry = Path(__file__).resolve().parents[1] / 'scripts/run_auto_open.sh'
    result = subprocess.run(['bash', str(entry)], env=environment,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout+result.stderr
    arguments = json.loads(capture.read_text())
    assert arguments[:3] == ['-m', 'gr00t.rl.collection_queue', 'manager']
    assert arguments[arguments.index('--batch-size')+1] == '8'
    assert arguments[arguments.index('--start')+1] == '5000'
    assert '--end' not in arguments
