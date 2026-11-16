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
