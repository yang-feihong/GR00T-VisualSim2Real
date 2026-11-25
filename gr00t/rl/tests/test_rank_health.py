"""Detect stalled ranks without treating logs or a heartbeat thread as real work."""

import json
import signal
from types import SimpleNamespace

import pytest

from gr00t.rl.batch_workflow import BatchRankError, run_rank_batches
from gr00t.rl.rank_health import RankHealth, RankTimeouts, progress_token


@pytest.mark.parametrize("text,expected", [
    ("stage=RANK_STARTUP", None),
    ("episode_step=50 elapsed_s=123.4\nstage=GRASP", ("episode_step", (50,))),
    ("stage=CAMERA_REPLAY cohort=2/7 frame=100/400", ("camera", (2, 100))),
    ("stage=CAMERA_REPLAY queue_tick=250", ("queue_tick", (250,))),
])
def test_only_actual_work_tokens_are_progress(text, expected):
    assert progress_token(text) == expected


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_timeouts_must_be_positive_and_finite(value):
    with pytest.raises(ValueError):
        RankTimeouts(progress_s=value)


def test_environment_configuration(monkeypatch):
    monkeypatch.setenv("AUTO_OPEN_INIT_TIMEOUT_S", "2200")
    monkeypatch.setenv("AUTO_OPEN_PROGRESS_TIMEOUT_S", "700")
    monkeypatch.setenv("AUTO_OPEN_CLEANUP_TIMEOUT_S", "200")
    assert RankTimeouts.from_environment() == RankTimeouts(2200, 700, 200)


def test_initialization_deadline_does_not_move_with_startup_log_updates(tmp_path):
    health = RankHealth(tmp_path, 100, RankTimeouts(1800, 600, 300))
    (tmp_path / "progress.txt").write_text("stage=RANK_STARTUP elapsed_s=1799")
    assert not health.observe(1899)["timed_out"]
    assert health.observe(1900)["timed_out"]
    assert health.observe(1900)["phase"] == "initialization"


def test_same_or_regressing_steps_do_not_refresh_deadline(tmp_path):
    health = RankHealth(tmp_path, 0, RankTimeouts(1800, 600, 300))
    path = tmp_path / "progress.txt"
    path.write_text("episode_step=50 elapsed_s=20")
    assert health.observe(20)["phase"] == "execution"
    path.write_text("episode_step=50 elapsed_s=5000 stage=DIFFERENT")
    assert not health.observe(619)["timed_out"]
    path.write_text("episode_step=40 elapsed_s=9000")
    assert health.observe(620)["timed_out"]


def test_actual_steps_refresh_execution_budget(tmp_path):
    health = RankHealth(tmp_path, 0, RankTimeouts(1800, 600, 300))
    path = tmp_path / "progress.txt"
    path.write_text("episode_step=0")
    health.observe(100)
    path.write_text("episode_step=50")
    assert not health.observe(699)["timed_out"]
    assert not health.observe(1298)["timed_out"]
    assert health.observe(1299)["timed_out"]


def test_replay_frame_reset_in_next_cohort_is_progress(tmp_path):
    health = RankHealth(tmp_path, 0, RankTimeouts())
    path = tmp_path / "progress.txt"
    path.write_text("stage=CAMERA_REPLAY cohort=1/2 frame=500/501")
    health.observe(100)
    path.write_text("stage=CAMERA_REPLAY cohort=2/2 frame=0/200")
    assert not health.observe(699)["timed_out"]
    assert health.last_progress == 699


def test_cleanup_has_absolute_deadline_despite_rewrites(tmp_path):
    health = RankHealth(tmp_path, 0, RankTimeouts())
    summary = tmp_path / "summary.json"
    summary.write_text("{}")
    assert health.observe(10)["phase"] == "cleanup"
    summary.write_text('{"rewritten": true}')
    (tmp_path / "progress.txt").write_text("episode_step=999")
    assert health.observe(310)["timed_out"]


def test_new_wave_ignores_stale_previous_wave_files(tmp_path):
    (tmp_path / "summary.json").write_text("{}")
    (tmp_path / "progress.txt").write_text("episode_step=999")
    health = RankHealth(tmp_path, 100, RankTimeouts())
    assert health.observe(101)["phase"] == "initialization"
    (tmp_path / "progress.txt").write_text("episode_step=0")
    assert health.observe(102)["phase"] == "execution"


@pytest.mark.parametrize("progress,summary,phase", [
    (None, False, "initialization"),
    ("episode_step=50", False, "execution"),
    ("stage=CAMERA_REPLAY queue_tick=0", False, "execution"),
    (None, True, "cleanup"),
])
def test_supervisor_aborts_alive_stalled_worker_and_cleans_group(
    tmp_path, monkeypatch, progress, summary, phase,
):
    clock = [0.0]
    signals = []
    monkeypatch.setattr("gr00t.rl.batch_workflow.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("gr00t.rl.batch_workflow.time.sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr("gr00t.rl.batch_workflow.os.killpg", lambda pid, sig: signals.append((pid, sig)))

    def popen(command, **kwargs):
        output = tmp_path / "logs/rank0-control"
        output.mkdir()
        if progress:
            (output / "progress.txt").write_text(progress)
        if summary:
            (output / "summary.json").write_text("{}")
        return SimpleNamespace(pid=99999999, poll=lambda: None, wait=lambda **kw: 0)

    with pytest.raises(BatchRankError, match=f"{phase} watchdog timeout") as error:
        run_rank_batches(tmp_path, [1], [2], entry="task.py", popen=popen,
                         timeouts=RankTimeouts(1, 1, 1))
    assert error.value.exit_code == 124
    report = json.loads((tmp_path / "logs/rank0.watchdog_error.json").read_text())
    assert report["phase"] == phase and report["entire_batch_invalid"]
    assert report["seeds"] == [1] and report["gpu"] == 2
    assert (99999999, signal.SIGTERM) in signals
    assert (99999999, signal.SIGKILL) in signals
    assert "watchdog timeout" in (tmp_path / "runtime_error.json").read_text()


@pytest.mark.parametrize("marker", [
    "alloc_device_async: out of memory", "CUDA out of memory",
    "CUDA_ERROR_ILLEGAL_ADDRESS", "CUDA error: an illegal memory access",
])
def test_fatal_gpu_error_aborts_before_teardown_can_hang(tmp_path, monkeypatch, marker):
    monkeypatch.setattr("gr00t.rl.batch_workflow.os.killpg", lambda *args: None)

    def popen(command, **kwargs):
        kwargs["stdout"].write(marker)
        kwargs["stdout"].flush()
        return SimpleNamespace(pid=99999999, poll=lambda: None, wait=lambda **kw: 0)

    with pytest.raises(BatchRankError, match="fatal GPU error"):
        run_rank_batches(tmp_path, [3], [0], entry="task.py", popen=popen)
    report = json.loads((tmp_path / "logs/rank0.watchdog_error.json").read_text())
    assert report["marker"] == marker


def test_error_split_across_bounded_console_reads_is_not_lost(tmp_path, monkeypatch):
    monkeypatch.setattr("gr00t.rl.batch_workflow.os.killpg", lambda *args: None)
    monkeypatch.setattr("gr00t.rl.batch_workflow.time.sleep", lambda seconds: None)

    def popen(command, **kwargs):
        kwargs["stdout"].write("x" * (256 * 1024 - 5) + "CUDA_ERROR_ILLEGAL_ADDRESS")
        kwargs["stdout"].flush()
        return SimpleNamespace(pid=99999999, poll=lambda: 0, wait=lambda **kw: 0)

    with pytest.raises(BatchRankError, match="fatal GPU error"):
        run_rank_batches(tmp_path, [3], [0], entry="task.py", popen=popen)


def test_logging_and_a_healthy_peer_do_not_hide_stalled_rank(tmp_path, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("gr00t.rl.batch_workflow.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("gr00t.rl.batch_workflow.time.sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr("gr00t.rl.batch_workflow.os.killpg", lambda *args: None)

    def popen(command, **kwargs):
        rank = int(kwargs["env"]["AUTO_OPEN_RANK"])
        output = tmp_path / f"logs/rank{rank}-control"
        output.mkdir()

        def poll():
            with (tmp_path / f"logs/rank{rank}.console.log").open("a") as stream:
                stream.write("worker still alive\n")
            if rank == 1:
                (output / "progress.txt").write_text(f"episode_step={int(clock[0] * 100)}")
            return None

        return SimpleNamespace(pid=99999990 + rank, poll=poll, wait=lambda **kw: 0)

    with pytest.raises(BatchRankError, match="rank=0 gpu=0: initialization watchdog timeout"):
        run_rank_batches(tmp_path, [0, 1], [0, 1], entry="task.py", popen=popen,
                         timeouts=RankTimeouts(1, 1, 1))
    assert not (tmp_path / "logs/rank1.watchdog_error.json").exists()


def _write_planning_work(directory, completed, session='current', **extra):
    (directory/'planning_progress.json').write_text(json.dumps(dict(
        session=session,completed_batches=completed,**extra)))


def test_completed_planning_batches_refresh_execution_but_rewrites_do_not(tmp_path):
    health=RankHealth(tmp_path,0,RankTimeouts(1800,600,300))
    (tmp_path/'progress.txt').write_text('episode_step=1234')
    health.observe(10)
    _write_planning_work(tmp_path,1)
    assert not health.observe(500)['timed_out']
    _write_planning_work(tmp_path,1,label='heartbeat',elapsed_s=9999)
    assert not health.observe(1099)['timed_out']
    assert health.observe(1100)['timed_out']


def test_new_completed_batches_can_progress_without_simulation_steps(tmp_path):
    health=RankHealth(tmp_path,0,RankTimeouts(1800,600,300))
    (tmp_path/'progress.txt').write_text('episode_step=1234')
    health.observe(10)
    _write_planning_work(tmp_path,58)
    health.observe(500)
    _write_planning_work(tmp_path,71)
    assert not health.observe(1000)['timed_out']
    _write_planning_work(tmp_path,70)
    assert not health.observe(1599)['timed_out']
    assert health.observe(1600)['timed_out']
    assert health.token==('episode_step',(1234,))


def test_planning_reports_do_not_extend_initialization_or_cleanup(tmp_path):
    health=RankHealth(tmp_path,0,RankTimeouts(1800,600,300))
    _write_planning_work(tmp_path,1)
    assert health.observe(1700)['phase']=='initialization'
    _write_planning_work(tmp_path,2)
    assert health.observe(1800)['timed_out']
    (tmp_path/'summary.json').write_text('{}')
    assert health.observe(1801)['phase']=='cleanup'
    (tmp_path/'progress.txt').write_text('episode_step=1234')
    _write_planning_work(tmp_path,3)
    assert health.observe(2101)['timed_out']


def test_old_wave_planning_session_cannot_refresh_new_wave(tmp_path):
    _write_planning_work(tmp_path,5,session='old')
    health=RankHealth(tmp_path,0,RankTimeouts(1800,600,300))
    (tmp_path/'progress.txt').write_text('episode_step=0')
    health.observe(10)
    _write_planning_work(tmp_path,6,session='old')
    assert health.observe(610)['timed_out']
    _write_planning_work(tmp_path,1,session='new')
    assert not health.observe(611)['timed_out']
    _write_planning_work(tmp_path,50,session='another')
    assert health.observe(1211)['timed_out']


@pytest.mark.parametrize('payload',['[]','{',json.dumps(dict(session='x',completed_batches=True)),
                                    json.dumps(dict(session='x',completed_batches=-1))])
def test_invalid_planning_reports_do_not_refresh_deadline(tmp_path,payload):
    health=RankHealth(tmp_path,0,RankTimeouts(1800,600,300))
    (tmp_path/'progress.txt').write_text('episode_step=0')
    health.observe(10)
    (tmp_path/'planning_progress.json').write_text(payload)
    assert health.observe(610)['timed_out']


def test_completed_work_reporter_has_no_timer_heartbeat_and_does_not_leak_context(tmp_path):
    from gr00t.rl.data_collection.progress import CompletedPlanningWork,reporting_planning_work,completed_planning_work
    now=[0.]
    work=CompletedPlanningWork(tmp_path,clock=lambda:now[0])
    with reporting_planning_work(work):
        completed_planning_work('certified_edges',8)
        now[0]=.1
        completed_planning_work('certified_edges',4)
        assert json.loads(work.path.read_text())['completed_batches']==1
        now[0]=2.
        completed_planning_work('certified_edges',2)
    data=json.loads(work.path.read_text())
    assert data['completed_batches']==3 and data['completed_queries']==14
    now[0]=10000.
    completed_planning_work('outside_active_planner',50)
    assert json.loads(work.path.read_text())==data
    work.completed('no_new_queries',0)
    assert json.loads(work.path.read_text())==data


def test_stage_entry_records_completed_search_work_in_rank_directory(tmp_path):
    import torch
    from enum import IntEnum
    from gr00t.rl.robot_control.stages import StagePlanningEvents
    from gr00t.rl.data_collection.progress import CompletedPlanningWork,completed_planning_work
    class Stage(IntEnum):ONE=1
    class Planner(StagePlanningEvents):
        def search(self,fsm,state,rows):
            completed_planning_work('newly_checked_edges',8)
            return 'finished'
    planner=Planner();planner.planning_work_progress=CompletedPlanningWork(tmp_path)
    fsm=SimpleNamespace(Stage=Stage,stage=torch.tensor([1]),recording_frame=1234)
    assert planner.execute_plan('search',fsm,{},torch.tensor([0]))=='finished'
    data=json.loads((tmp_path/'planning_progress.json').read_text())
    assert data['completed_batches']==1 and data['completed_queries']==8
    assert data['label']=='newly_checked_edges'
    completed_planning_work('outside_stage',10)
    assert json.loads((tmp_path/'planning_progress.json').read_text())==data


def test_timeout_trace_only_signals_managed_entry_with_registered_handler(tmp_path):
    import signal
    from gr00t.rl.rank_health import request_process_trace
    proc=tmp_path/'123';proc.mkdir()
    (proc/'cmdline').write_bytes(b'python3\0/workspace/gr00t/rl/scripts/doorman_auto_open.py\0')
    (proc/'status').write_text('SigCgt:\t0000000000000000\n')
    calls=[]
    send=lambda *args:calls.append(args)
    assert not request_process_trace(123,proc_root=tmp_path,send_signal=send)['requested']
    assert not calls
    (proc/'status').write_text(f'SigCgt:\t{1 << (signal.SIGUSR1-1):016x}\n')
    assert request_process_trace(123,proc_root=tmp_path,send_signal=send)['requested']
    assert calls==[(123,signal.SIGUSR1)]
    (proc/'cmdline').write_bytes(b'python3\0/unrelated.py\0')
    assert not request_process_trace(123,proc_root=tmp_path,send_signal=send)['requested']
    assert len(calls)==1
