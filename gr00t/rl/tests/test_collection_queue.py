"""Seed ownership and independent, complete GPU workflows without simulation."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading

import pytest

from gr00t.rl.collection_queue import SeedAllocator, make_server, request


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
def test_shared_shell_entry_routes_official_tasks_through_allocator(tmp_path, task, relative_entry):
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
                       AUTO_OPEN_MODE='official', AUTO_OPEN_TASK=task, GPU_IDS='0,1',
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
    assert all(len(j['seeds']) == 48 and j['state'] == 'complete' for j in state['jobs'])
