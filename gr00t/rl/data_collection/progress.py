"""Atomic task-agnostic stage progress reporting."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import time
import uuid

_PLANNING_WORK = ContextVar('completed_planning_work', default=None)


class CompletedPlanningWork:
    """Report completed bounded search work, never a timer-driven heartbeat."""
    def __init__(self, output_dir, *, clock=time.monotonic):
        self.path = output_dir / 'planning_progress.json'
        self.session = uuid.uuid4().hex
        self.completed_batches = 0
        self.completed_queries = 0
        self.clock = clock
        self.last_write = float('-inf')

    def completed(self, label, units):
        if not isinstance(units, int) or units < 0:
            raise ValueError('Completed planning work requires a nonnegative integer count')
        if not units:
            return
        self.completed_batches += 1
        self.completed_queries += units
        now = self.clock()
        if now - self.last_write < 1.:
            return
        data = dict(session=self.session, completed_batches=self.completed_batches,
                    completed_queries=self.completed_queries, label=label)
        temporary = self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(data) + '\n')
        temporary.replace(self.path)
        self.last_write = now


@contextmanager
def reporting_planning_work(reporter):
    token = _PLANNING_WORK.set(reporter)
    try:
        yield
    finally:
        _PLANNING_WORK.reset(token)


def completed_planning_work(label, units):
    reporter = _PLANNING_WORK.get()
    if reporter is not None:
        reporter.completed(label, units)

def write_progress_text(output_dir, text):
    path = output_dir / "progress.txt"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _write_stage_progress(output_dir, stage_enum, fsm, episode_step, elapsed_s):
    stages = fsm.stage.detach().cpu().numpy()
    stage_steps = fsm.stage_steps.detach().cpu().numpy()
    lines = [f"episode_step={episode_step} elapsed_s={elapsed_s:.1f}"]
    for value in sorted(set(int(item) for item in stages)):
        mask = stages == value
        name = stage_enum(value).name
        steps = stage_steps[mask]
        limit = int(fsm.stage_limits[value].item())
        budget = "terminal" if limit <= 0 else str(limit)
        lines.append(
            f"stage={name} count={int(mask.sum())} "
            f"stage_steps={int(steps.min())}-{int(steps.max())}/{budget}"
        )
    write_progress_text(output_dir, "\n".join(lines) + "\n")
    return fsm.stage.detach().clone()
