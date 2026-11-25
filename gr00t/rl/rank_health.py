"""Wall-clock liveness supervision, independent of simulation/task acceptance."""

import math
import json
import os
import re
import signal
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RankTimeouts:
    initialization_s: float = 1800
    progress_s: float = 600
    cleanup_s: float = 300

    def __post_init__(self):
        if any(not math.isfinite(value) or value <= 0 for value in (
            self.initialization_s, self.progress_s, self.cleanup_s,
        )):
            raise ValueError("Rank watchdog timeouts must be finite and positive")

    @classmethod
    def from_environment(cls):
        return cls(**{
            name: float(os.environ.get(variable, default))
            for name, variable, default in (
                ("initialization_s", "AUTO_OPEN_INIT_TIMEOUT_S", 1800),
                ("progress_s", "AUTO_OPEN_PROGRESS_TIMEOUT_S", 600),
                ("cleanup_s", "AUTO_OPEN_CLEANUP_TIMEOUT_S", 300),
            )
        })


def _signature(path):
    try:
        stat = path.stat()
        return stat.st_ino, stat.st_mtime_ns, stat.st_size
    except FileNotFoundError:
        return None


def progress_token(text):
    """Only completed simulation/render work counts, not log writes or elapsed time."""
    for key in ("episode_step", "queue_tick"):
        match = re.search(rf"\b{key}=(\d+)", text)
        if match:
            return key, (int(match[1]),)
    if "stage=CAMERA_REPLAY" in text:
        cohort = re.search(r"\bcohort=(\d+)/", text)
        frame = re.search(r"\bframe=(\d+)/", text)
        if cohort and frame:
            return "camera", (int(cohort[1]), int(frame[1]))
    return None


def _planning_work_token(path):
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    session, completed = data.get('session'), data.get('completed_batches')
    if not isinstance(session, str) or not session or type(completed) is not int or completed <= 0:
        return None
    return session, completed


class RankHealth:
    def __init__(self, directory, now, timeouts):
        self.directory = Path(directory)
        self.timeouts = timeouts
        self.started = self.last_progress = now
        self.cleanup_started = None
        self.token = None
        self.initial_summary = _signature(self.directory / "summary.json")
        self.progress_signature = _signature(self.directory / "progress.txt")
        prior = _planning_work_token(self.directory / 'planning_progress.json')
        self.prior_planning_session = None if prior is None else prior[0]
        self.planning_token = None

    def observe(self, now):
        summary = _signature(self.directory / "summary.json")
        if summary is not None and summary != self.initial_summary and self.cleanup_started is None:
            self.cleanup_started = now
        signature = _signature(self.directory / "progress.txt")
        if signature is not None and signature != self.progress_signature:
            self.progress_signature = signature
            try:
                text = (self.directory / "progress.txt").read_text()
            except FileNotFoundError:
                text = ""
            token = progress_token(text)
            if token is not None and (self.token is None or (
                token[0] == self.token[0] and token[1] > self.token[1]
            )):
                self.token = token
                self.last_progress = now
        work = _planning_work_token(self.directory / 'planning_progress.json')
        if work is not None and work[0] != self.prior_planning_session and (
            self.planning_token is None or (
                work[0] == self.planning_token[0] and work[1] > self.planning_token[1]
            )
        ):
            self.planning_token = work
            # Work during startup cannot move its absolute deadline, and
            # neither planning nor simulation can extend cleanup.
            if self.token is not None and self.cleanup_started is None:
                self.last_progress = now
        if self.cleanup_started is not None:
            phase, since, limit = "cleanup", self.cleanup_started, self.timeouts.cleanup_s
        elif self.token is not None:
            phase, since, limit = "execution", self.last_progress, self.timeouts.progress_s
        else:
            phase, since, limit = "initialization", self.started, self.timeouts.initialization_s
        return {
            "phase": phase, "elapsed_s": now - self.started,
            "inactive_s": now - since, "limit_s": limit,
            "timed_out": now - since >= limit, "progress_token": self.token,
            "planning_progress_token": self.planning_token,
        }


def process_snapshot(pid):
    """Best-effort Linux evidence without ptrace, GPU calls or signals to the worker."""
    result = {}
    for name in ("status", "wchan"):
        try:
            result[name] = (Path("/proc") / str(pid) / name).read_text()[:8192]
        except OSError as error:
            result[name] = str(error)
    return result


def request_process_trace(pid, *, proc_root=Path('/proc'), send_signal=os.kill):
    """Ask our registered faulthandler for a stack before a stalled rank dies.

    Never signal an unrelated process or a Python startup that has not yet
    installed the entry point's SIGUSR1 handler.
    """
    if not hasattr(signal, 'SIGUSR1'):
        return dict(requested=False, reason='signal_unavailable')
    try:
        proc = Path(proc_root) / str(pid)
        args = (proc / 'cmdline').read_bytes().split(bytes([0]))
        status = (proc / 'status').read_text()
        caught = re.search(r'^SigCgt:\s*([0-9a-fA-F]+)', status, re.MULTILINE)
        if len(args) < 2 or not args[1].endswith(b'/doorman_auto_open.py'):
            return dict(requested=False, reason='not_managed_entry')
        if caught is None or not int(caught.group(1), 16) & (1 << (signal.SIGUSR1 - 1)):
            return dict(requested=False, reason='handler_not_registered')
        send_signal(pid, signal.SIGUSR1)
        return dict(requested=True, signal='SIGUSR1', destination='rank_console_log')
    except OSError as error:
        return dict(requested=False, reason=str(error))
