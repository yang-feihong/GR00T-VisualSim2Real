"""Door and pick ranks are persistent multi-environment processes, not seed queues."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gr00t.rl.batch_workflow import BatchRankError, bind_rank_parent_lifetime, run_rank_batches


@pytest.mark.parametrize('configured,expected', [(None, 8), (50, 8), (4, 4)])
def test_replay_limits_scene_allocation_to_camera_pool(configured, expected):
    from gr00t.rl.batch_workflow import replay_environment_limit

    arguments = ['--replay_source_dataset_dir', '/source',
                 '--replay_render_batch_size', '8', '--collection_camera_mode', 'dual']
    assert replay_environment_limit(arguments, configured) == expected


def test_camera_pool_limit_preserves_fifty_environment_physics():
    from gr00t.rl.batch_workflow import replay_environment_limit

    assert replay_environment_limit(['--collection_camera_mode', 'none'], 50) == 50


@pytest.mark.parametrize('oom', [False, True])
def test_replay_waves_keep_rooms_separate_and_backoff_only_the_affected_room(
        tmp_path, monkeypatch, oom):
    source = tmp_path / 'canonical'
    scenes = {seed: ('heavy' if seed < 5 else 'other') for seed in range(12)}
    for seed, scene in scenes.items():
        metadata = source / f'shards/episode-seed{seed}/meta/simulation_provenance.json'
        metadata.parent.mkdir(parents=True)
        metadata.write_text(json.dumps({'episodes': {'0': {'vlnverse_doorway': {'scene_id': scene}}}}))
    calls = []
    output_root = tmp_path / 'render'
    monkeypatch.setattr('gr00t.rl.batch_workflow.os.killpg', lambda *args: None)
    monkeypatch.setattr('gr00t.rl.batch_workflow.time.sleep', lambda *args: None)

    def popen(command, **kwargs):
        assigned = list(map(int, command[command.index('--episode_seeds') + 1:
                                        command.index('--batched_envs')]))
        assert len({scenes[seed] for seed in assigned}) == 1
        calls.append(assigned)
        failed = oom and len(calls) == 1
        if failed:
            kwargs['stdout'].write('CUDA out of memory\n')
            kwargs['stdout'].flush()
        else:
            for seed in assigned:
                report = output_root / f'shards/episode-seed{seed}/meta/acceptance_report.json'
                report.parent.mkdir(parents=True)
                report.write_text('{}')
        return SimpleNamespace(pid=1000000000 + len(calls), poll=lambda: 1 if failed else 0,
                               wait=lambda **kw: 1 if failed else 0)

    # Deliberately interleave rooms: no input ordering or seed may be dropped.
    seeds = [0, 5, 1, 6, 2, 7, 3, 8, 4, 9, 10, 11]
    run_rank_batches(output_root, seeds, [0], entry='task.py', require_summary=False,
                     arguments=['--replay_source_dataset_dir', str(source)],
                     max_envs_per_rank=50, popen=popen)
    expected = [[0, 1, 2, 3, 4], list(range(5, 12))]
    if oom:
        expected[1:1] = [[0, 1], [2, 3], [4]]
    assert calls == expected
    manifest = json.loads((output_root / 'rank_assignment.json').read_text())
    assert sorted(seed for wave in manifest['ranks'][0]['waves'] for seed in wave) == list(range(12))
    assert manifest['requested_seeds'] == seeds


def test_replay_oom_halves_remaining_waves_preserving_completed_shards(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr('gr00t.rl.batch_workflow.os.killpg', lambda *args: None)
    monkeypatch.setattr('gr00t.rl.batch_workflow.time.sleep', lambda *args: None)

    def popen(command, **kwargs):
        assigned = list(map(int, command[command.index('--episode_seeds') + 1:
                                        command.index('--batched_envs')]))
        calls.append(assigned)
        failed = len(calls) == 2
        for seed in assigned:
            report = tmp_path / 'shards' / f'episode-seed{seed}/meta/acceptance_report.json'
            report.parent.mkdir(parents=True)
            report.write_text(json.dumps({'attempt': len(calls)}))
        if failed:
            kwargs['stdout'].write('Warp CUDA error 2: out of memory\n')
            kwargs['stdout'].flush()
        return SimpleNamespace(pid=1000000000 + len(calls), poll=lambda: 1 if failed else 0,
                               wait=lambda **kw: 1 if failed else 0)

    run_rank_batches(tmp_path, range(20), [0], entry='task.py', require_summary=False,
                     arguments=['--replay_source_dataset_dir', '/immutable-source'],
                     max_envs_per_rank=50, popen=popen)
    assert calls == [list(range(8)), list(range(8, 16)), list(range(8, 12)),
                     list(range(12, 16)), list(range(16, 20))]
    manifest = json.loads((tmp_path / 'rank_assignment.json').read_text())
    assert manifest['ranks'][0]['waves'] == [calls[0], *calls[2:]]
    assert manifest['ranks'][0]['simultaneous_environments'] == 4
    assert manifest['replay_memory_backoffs'][0]['canonical_recomputed'] is False
    for seed in range(20):
        report = tmp_path / 'shards' / f'episode-seed{seed}/meta/acceptance_report.json'
        assert json.loads(report.read_text())['attempt'] != 2
    archived = tmp_path / 'logs/replay-oom/attempt-1'
    assert 'out of memory' in (archived / 'rank0.console.log').read_text()
    assert (archived / 'episode-seed8/meta/acceptance_report.json').is_file()


@pytest.mark.parametrize('replay,seeds,marker', [
    (False, range(50), 'CUDA out of memory'),
    (True, [0], 'CUDA out of memory'),
    (True, range(8), 'CUDA error: an illegal memory access'),
])
def test_replay_backoff_never_masks_physics_single_env_or_illegal_access(
        tmp_path, monkeypatch, replay, seeds, marker):
    calls = []
    monkeypatch.setattr('gr00t.rl.batch_workflow.os.killpg', lambda *args: None)

    def popen(command, **kwargs):
        calls.append(command)
        kwargs['stdout'].write(marker + '\n')
        kwargs['stdout'].flush()
        return SimpleNamespace(pid=1000000000, poll=lambda: 1, wait=lambda **kw: 1)

    with pytest.raises(BatchRankError, match='fatal GPU error'):
        run_rank_batches(tmp_path, seeds, [0], entry='task.py', require_summary=False,
                         arguments=['--replay_source_dataset_dir', '/source'] if replay else [],
                         max_envs_per_rank=50, popen=popen)
    assert len(calls) == 1


@pytest.mark.parametrize('age,expires', [(30, False), (120, False), (121, True)])
def test_launch_lease_allows_load_delays_but_expires(tmp_path, monkeypatch, age, expires):
    from gr00t.rl.batch_workflow import check_launch_lease

    lease = tmp_path / 'lease'
    lease.touch()
    os.utime(lease, (1000, 1000))
    monkeypatch.setenv('AUTO_OPEN_LAUNCH_LEASE', str(lease))
    now = [0.]
    monkeypatch.setattr('gr00t.rl.filesystem_lease.time.monotonic', lambda: now[0])
    check_launch_lease()
    now[0] = age
    if expires:
        with pytest.raises(InterruptedError, match='heartbeat expired: age=121.0s'):
            check_launch_lease()
    else:
        check_launch_lease()


def test_removed_launch_lease_still_stops_immediately(tmp_path, monkeypatch):
    from gr00t.rl.batch_workflow import check_launch_lease

    monkeypatch.setenv('AUTO_OPEN_LAUNCH_LEASE', str(tmp_path / 'missing'))
    with pytest.raises(InterruptedError, match='lease removed'):
        check_launch_lease()


def test_lease_removed_between_existence_check_and_stat_is_manual_stop(tmp_path, monkeypatch):
    from gr00t.rl.batch_workflow import check_launch_lease

    lease = tmp_path/'lease'
    lease.touch()
    monkeypatch.setenv('AUTO_OPEN_LAUNCH_LEASE', str(lease))
    original = Path.stat
    calls = 0
    def stat(path, *args, **kwargs):
        nonlocal calls
        if path == lease:
            calls += 1
            if calls == 2:
                lease.unlink()
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'stat', stat)
    with pytest.raises(InterruptedError, match='lease removed'):
        check_launch_lease()


@pytest.mark.parametrize('configured_limit', [2])
def test_bounded_replay_waves_keep_both_gpus_busy_and_finalize_every_seed(tmp_path, monkeypatch, configured_limit):
    calls = []
    monkeypatch.setattr("gr00t.rl.batch_workflow.os.killpg", lambda *args: None)

    def popen(command, **kwargs):
        begin = command.index("--episode_seeds") + 1
        end = command.index("--batched_envs")
        assigned = list(map(int, command[begin:end]))
        calls.append((kwargs["env"]["CUDA_VISIBLE_DEVICES"], assigned))
        for seed in assigned:
            report = tmp_path / "shards" / f"episode-seed{seed}/meta/acceptance_report.json"
            report.parent.mkdir(parents=True)
            report.write_text("{}")
        return SimpleNamespace(pid=1000000000 + len(calls), poll=lambda: 0, wait=lambda **kw: 0)

    run_rank_batches(tmp_path, range(11), [0, 1], entry="task.py", require_summary=False,
                     max_envs_per_rank=configured_limit, popen=popen)
    assert calls == [("0", [0, 1]), ("1", [6, 7]), ("0", [2, 3]),
                     ("1", [8, 9]), ("0", [4, 5]), ("1", [10])]
    assert sorted(seed for _, assigned in calls for seed in assigned) == list(range(11))
    manifest = json.loads((tmp_path / "rank_assignment.json").read_text())
    assert [r["simultaneous_environments"] for r in manifest["ranks"]] == [configured_limit, configured_limit]


def test_later_replay_wave_cannot_succeed_with_missing_seed_data(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("gr00t.rl.batch_workflow.os.killpg", lambda *args: None)

    def popen(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            for seed in [0, 1]:
                report = tmp_path / "shards" / f"episode-seed{seed}/meta/acceptance_report.json"
                report.parent.mkdir(parents=True)
                report.write_text("{}")
        return SimpleNamespace(pid=1000000000 + len(calls), poll=lambda: 0, wait=lambda **kw: 0)

    with pytest.raises(BatchRankError, match="seed=2 has no finalized acceptance shard"):
        run_rank_batches(tmp_path, range(4), [0], entry="task.py", require_summary=False,
                         max_envs_per_rank=2, popen=popen)


def test_1000_seeds_start_exactly_four_persistent_rank_processes(tmp_path):
    calls = []

    def popen(command, **kwargs):
        rank = len(calls)
        calls.append((command, kwargs))
        begin = command.index("--episode_seeds") + 1
        end = command.index("--batched_envs")
        seeds = [int(value) for value in command[begin:end]]
        assert seeds == list(range(rank * 250, (rank + 1) * 250))
        assert command[end + 1] == "250"
        output = (Path(command[command.index("--output_dir") + 1]) / "logs"
                  / f"rank{kwargs['env']['AUTO_OPEN_RANK']}-control")
        output.mkdir()
        (output / "summary.json").write_text("{}")
        for seed in seeds:
            report = tmp_path / "shards" / f"episode-seed{seed}/meta/acceptance_report.json"
            report.parent.mkdir(parents=True)
            report.write_text(json.dumps({"episodes": [{"seed": seed}]}))
        return SimpleNamespace(pid=1000000000 + rank, poll=lambda: 0, wait=lambda **kw: 0)

    run_rank_batches(tmp_path, range(1000), range(4), entry="task.py", popen=popen)
    assert len(calls) == 4
    assert [kw["env"]["CUDA_VISIBLE_DEVICES"] for _, kw in calls] == ["0", "1", "2", "3"]
    assert all(
        kw["env"]["AUTO_OPEN_MANAGED_RANK_PARENT_PID"] == str(os.getpid()) for _, kw in calls
    )


def test_clean_exit_without_all_seed_shards_is_a_batch_failure(tmp_path):
    def popen(command, **kwargs):
        output = (Path(command[command.index("--output_dir") + 1]) / "logs"
                  / f"rank{kwargs['env']['AUTO_OPEN_RANK']}-control")
        output.mkdir()
        (output / "summary.json").write_text("{}")
        return SimpleNamespace(pid=1000000000, poll=lambda: 0, wait=lambda **kw: 0)

    with pytest.raises(RuntimeError, match="no finalized acceptance shard"):
        run_rank_batches(tmp_path, [1, 2], [0], entry="task.py", popen=popen)
    report = json.loads((tmp_path / "runtime_error.json").read_text())
    assert report["requested_episodes"] == 2
    assert report["execution_model"] == "persistent_gpu_ranks_batched_environments"


@pytest.mark.parametrize("task_arguments", [("--door_scene", "vlnverse"), ("--task_kind", "pick")])
@pytest.mark.parametrize("count,width", [(16, 8), (96, 48)])
def test_contiguous_ranks_launch_online_and_canonical_widths(tmp_path, task_arguments, count, width):
    calls = []

    def popen(command, **kwargs):
        begin = command.index("--episode_seeds") + 1
        end = command.index("--batched_envs")
        assigned = list(map(int, command[begin:end]))
        assert len(assigned) == width and command[end + 1] == str(width)
        output = (Path(command[command.index("--output_dir") + 1]) / "logs"
                  / f"rank{kwargs['env']['AUTO_OPEN_RANK']}-control")
        output.mkdir(exist_ok=True)
        (output / "summary.json").write_text("{}")
        for seed in assigned:
            report = tmp_path / "shards" / f"episode-seed{seed}/meta/acceptance_report.json"
            report.parent.mkdir(parents=True)
            report.write_text("{}")
        calls.append(assigned)
        return SimpleNamespace(pid=1000000000 + len(calls), poll=lambda: 0, wait=lambda **kw: 0)

    run_rank_batches(
        tmp_path, range(count), [0, 1], entry="task.py", arguments=task_arguments, max_envs_per_rank=width, popen=popen
    )
    assert calls == [list(range(width)), list(range(width, count))]
    manifest = json.loads((tmp_path / "rank_assignment.json").read_text())
    assert manifest["strategy"] == "contiguous"
    assert [rank["simultaneous_environments"] for rank in manifest["ranks"]] == [width] * 2


@pytest.mark.parametrize("status,expected", [(17, 17), (-9, 137), (137, 137)])
def test_rank_failure_preserves_exit_status_and_cleans_exited_group(
    tmp_path, monkeypatch, status, expected
):
    signals = []
    monkeypatch.setattr(
        "gr00t.rl.batch_workflow.os.killpg", lambda pid, sig: signals.append((pid, sig))
    )
    process = SimpleNamespace(pid=12345, poll=lambda: status, wait=lambda **kw: status)
    with pytest.raises(BatchRankError) as caught:
        run_rank_batches(tmp_path, [1], [2], entry="task.py", popen=lambda *a, **kw: process)
    assert caught.value.exit_code == expected
    assert "gpu=2" in str(caught.value)
    assert signals == [(12345, signal.SIGTERM), (12345, signal.SIGKILL)]


def test_unmanaged_process_does_not_bind_its_parent(monkeypatch):
    monkeypatch.delenv("AUTO_OPEN_LAUNCH_LEASE", raising=False)
    monkeypatch.delenv("AUTO_OPEN_MANAGED_RANK_PARENT_PID", raising=False)
    assert not bind_rank_parent_lifetime()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux parent-death signal")
@pytest.mark.parametrize("with_lease", [False, True])
def test_rank_dies_when_supervisor_is_killed_even_if_rank_ignores_term(tmp_path, with_lease):
    ready = tmp_path / "ready"
    worker = (
        "from gr00t.rl.batch_workflow import bind_rank_parent_lifetime; "
        "import signal,time; from pathlib import Path; "
        "bind_rank_parent_lifetime(); signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"Path({str(ready)!r}).write_text('ready'); time.sleep(60)"
    )
    supervisor = (
        "import subprocess,sys,os; "
        f"p=subprocess.Popen([sys.executable,'-c',{worker!r}], "
        "env=dict(os.environ,AUTO_OPEN_MANAGED_RANK_PARENT_PID=str(os.getpid()),"
        f"AUTO_OPEN_LAUNCH_LEASE={'managed-test'!r} if {with_lease!r} else '')); "
        "print(p.pid,flush=True); p.wait()"
    )
    parent = subprocess.Popen([sys.executable, "-c", supervisor], stdout=subprocess.PIPE, text=True)
    child = int(parent.stdout.readline())
    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready.exists(), "worker did not bind its supervisor lifetime"
        parent.kill()
        parent.wait(timeout=5)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = Path(f"/proc/{child}/status")
            if not status.exists() or "State:\tZ" in status.read_text():
                break
            time.sleep(0.02)
        else:
            pytest.fail("rank survived its supervisor's SIGKILL")
    finally:
        if parent.poll() is None:
            parent.kill()
        parent.wait(timeout=5)
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass
        parent.stdout.close()


def test_pick_preparation_binds_immediate_parent_not_rank_supervisor(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from gr00t.rl.pick import scene

    monkeypatch.setenv("AUTO_OPEN_MANAGED_RANK_PARENT_PID", "99999999")
    monkeypatch.setattr(scene.Path, "glob", lambda self, pattern: iter([tmp_path]))

    def run(command, *, check, env):
        assert check
        assert env["AUTO_OPEN_MANAGED_RANK_PARENT_PID"] == str(os.getpid())
        (tmp_path / "prepared_scenes.json").write_text('[{"seed": 1, "episode": {}}]')

    monkeypatch.setattr(scene.subprocess, "run", run)
    args = SimpleNamespace(
        episode_seeds=[1],
        seed=1,
        output_dir=tmp_path,
        task_kind="pick_basket",
        pick_scenes_root=tmp_path,
        pick_support="any",
        pick_episode_manifest=None,
        pick_scene_id=None,
        pick_asset=None,
        replay_source_dataset_dir=None,
    )
    assert scene.prepare_shared_rank(args)


def test_missing_collision_mesh_invalidates_batch_while_worker_is_still_alive(tmp_path, monkeypatch):
    monkeypatch.setattr("gr00t.rl.batch_workflow.os.killpg", lambda *args: None)

    def popen(command, **kwargs):
        kwargs["stdout"].write("[Warning] Unable to create triangle mesh for:/World/Room/table\n")
        kwargs["stdout"].flush()
        return SimpleNamespace(pid=1000000000, poll=lambda: None, wait=lambda **kw: 0)

    with pytest.raises(BatchRankError, match="missing simulation collision mesh"):
        run_rank_batches(tmp_path, [0], [0], entry="task.py", popen=popen)
    report = json.loads((tmp_path / "simulation_integrity_error.json").read_text())
    assert report["entire_batch_invalid"]


def test_progress_disappearing_during_read_does_not_abort_rank(tmp_path, monkeypatch):
    progress = tmp_path / "logs/rank0-control/progress.txt"
    original_read = Path.read_text
    reads = []

    def read_text(path, *args, **kwargs):
        if path == progress:
            reads.append(path)
            raise FileNotFoundError(path)
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr("gr00t.rl.batch_workflow.os.killpg", lambda *args: None)

    def popen(command, **kwargs):
        progress.parent.mkdir(exist_ok=True)
        progress.write_text("episode_step=1")
        report = tmp_path / "shards/episode-seed0/meta/acceptance_report.json"
        report.parent.mkdir(parents=True)
        report.write_text("{}")
        return SimpleNamespace(pid=1000000000, poll=lambda: 0, wait=lambda **kw: 0)

    run_rank_batches(tmp_path, [0], [0], entry="task.py", require_summary=False, popen=popen)
    assert reads


def test_startup_trace_paths_keep_rank_wave_and_process_identity(tmp_path):
    calls=[]
    def popen(command,**kwargs):
        calls.append(kwargs['env'])
        seeds=command[command.index('--episode_seeds')+1:command.index('--batched_envs')]
        for seed in seeds:
            report=tmp_path/'shards'/f'episode-seed{seed}'/'meta/acceptance_report.json'
            report.parent.mkdir(parents=True,exist_ok=True);report.write_text('{}')
        return SimpleNamespace(pid=1000000000+len(calls),poll=lambda:0,wait=lambda **kw:0)
    run_rank_batches(tmp_path,[0,1],[3],entry='task.py',max_envs_per_rank=1,
                     require_summary=False,popen=popen)
    assert [env['AUTO_OPEN_RANK_WAVE'] for env in calls]==['1','2']
    assert all(env['AUTO_OPEN_RANK']=='0' and env['CUDA_VISIBLE_DEVICES']=='3' for env in calls)
    assert 'rank0.wave1.startup.pid{pid}.jsonl' in calls[0]['AUTO_OPEN_STARTUP_TIMING_FILE']
    assert 'rank0.wave2.startup.pid{pid}.jsonl' in calls[1]['AUTO_OPEN_STARTUP_TIMING_FILE']
    assert all(int(env['AUTO_OPEN_RANK_STARTED_NS'])>0 for env in calls)
