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


@pytest.mark.parametrize('count,free_values,expected', [(4, ['4000', '6000', '24000'], 4),
                                                        (8, ['4000', '6000', '24000'], 4)])
def test_room_memory_wait_preserves_cancellation_and_does_not_launch_early(monkeypatch, count, free_values, expected):
    from gr00t.rl.batch_workflow import wait_for_room_memory

    available = iter(free_values)
    checks, sleeps = [], []
    monkeypatch.setattr('gr00t.rl.batch_workflow.subprocess.check_output', lambda *a, **k: next(available))
    monkeypatch.setattr('gr00t.rl.batch_workflow.time.sleep', lambda delay: sleeps.append(delay))
    assert wait_for_room_memory(['--door_scene', 'vlnverse'], 2, count, lambda: checks.append(True)) == expected
    assert len(checks) == 3
    assert sleeps == [2, 2]


@pytest.mark.parametrize('free_mib,expected', [(36000, 8), (24000, 4), (12000, 2), (9000, 1)])
def test_room_memory_uses_available_wave_capacity(monkeypatch, free_mib, expected):
    from gr00t.rl.batch_workflow import wait_for_room_memory

    monkeypatch.setattr('gr00t.rl.batch_workflow.subprocess.check_output', lambda *a, **k: str(free_mib))
    assert wait_for_room_memory(['--door_scene', 'vlnverse'], 0, 8, lambda: None) == expected


def test_room_memory_wait_does_not_query_other_tasks(monkeypatch):
    from gr00t.rl.batch_workflow import wait_for_room_memory

    monkeypatch.setattr('gr00t.rl.batch_workflow.subprocess.check_output', lambda *a, **k: pytest.fail('unrelated task'))
    wait_for_room_memory(['--task_kind', 'pick'], 0, 4, lambda: None)


@pytest.mark.parametrize('age,expires', [(30, False), (120, False), (121, True)])
def test_launch_lease_allows_load_delays_but_expires(tmp_path, monkeypatch, age, expires):
    from gr00t.rl.batch_workflow import check_launch_lease

    lease = tmp_path / 'lease'
    lease.touch()
    os.utime(lease, (1000, 1000))
    monkeypatch.setenv('AUTO_OPEN_LAUNCH_LEASE', str(lease))
    monkeypatch.setattr('gr00t.rl.batch_workflow.time.time', lambda: 1000 + age)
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


@pytest.mark.parametrize('configured_limit', [2, 4])
def test_bounded_replay_waves_keep_both_gpus_busy_and_finalize_every_seed(tmp_path, monkeypatch, configured_limit):
    calls = []
    monkeypatch.setattr("gr00t.rl.batch_workflow.os.killpg", lambda *args: None)
    monkeypatch.setattr('gr00t.rl.batch_workflow.wait_for_room_memory', lambda args, gpu, count, check: min(count, 2))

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
    assert calls == [("0", [0, 2]), ("1", [1, 3]), ("0", [4, 6]),
                     ("1", [5, 7]), ("0", [8, 10]), ("1", [9])]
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
        assert seeds == list(range(rank, 1000, 4))
        assert command[end + 1] == "250"
        output = Path(command[command.index("--output_dir") + 1])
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
        output = Path(command[command.index("--output_dir") + 1])
        output.mkdir()
        (output / "summary.json").write_text("{}")
        return SimpleNamespace(pid=1000000000, poll=lambda: 0, wait=lambda **kw: 0)

    with pytest.raises(RuntimeError, match="no finalized acceptance shard"):
        run_rank_batches(tmp_path, [1, 2], [0], entry="task.py", popen=popen)
    report = json.loads((tmp_path / "runtime_error.json").read_text())
    assert report["requested_episodes"] == 2
    assert report["execution_model"] == "persistent_gpu_ranks_batched_environments"


def test_asset_affinity_launches_four_100_environment_processes_not_seed_queues(tmp_path):
    calls = []
    affinity = {str(seed): {"key": f"room_{seed % 8}", "weight": 1} for seed in range(400)}

    def popen(command, **kwargs):
        begin = command.index("--episode_seeds") + 1
        end = command.index("--batched_envs")
        assigned = list(map(int, command[begin:end]))
        assert len(assigned) == 100 and command[end + 1] == "100"
        output = Path(command[command.index("--output_dir") + 1])
        output.mkdir()
        (output / "summary.json").write_text("{}")
        for seed in assigned:
            report = tmp_path / "shards" / f"episode-seed{seed}/meta/acceptance_report.json"
            report.parent.mkdir(parents=True)
            report.write_text("{}")
        calls.append(assigned)
        return SimpleNamespace(pid=1000000000 + len(calls), poll=lambda: 0, wait=lambda **kw: 0)

    run_rank_batches(
        tmp_path, range(400), range(4), entry="task.py", affinity=affinity, popen=popen
    )
    assert len(calls) == 4
    assert sorted(seed for assigned in calls for seed in assigned) == list(range(400))
    manifest = json.loads((tmp_path / "rank_assignment.json").read_text())
    assert manifest["strategy"] == "asset_affinity"
    assert [rank["simultaneous_environments"] for rank in manifest["ranks"]] == [100] * 4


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
