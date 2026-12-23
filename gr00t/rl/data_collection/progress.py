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
        self.latency_path = output_dir / 'planning_latency.jsonl'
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

    def planned(self, label, rows, frame_index, host_wall_s):
        # Host latency includes existing device waits, but adds no CUDA sync.
        with self.latency_path.open('a') as stream:
            stream.write(json.dumps(dict(session=self.session, label=label,
                rows=rows, frame_index=frame_index, host_wall_s=host_wall_s))+'\n')


@contextmanager
def reporting_planning_work(reporter):
    token = _PLANNING_WORK.set(reporter)
    try:
        yield
    finally:
        _PLANNING_WORK.reset(token)


@contextmanager
def timing_planning_work(label, rows, frame_index):
    reporter = _PLANNING_WORK.get()
    callback = getattr(reporter, 'planned', None)
    if callback is None:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        callback(label, rows, frame_index, time.perf_counter()-start)


def completed_planning_work(label, units):
    reporter = _PLANNING_WORK.get()
    if reporter is not None:
        reporter.completed(label, units)

def write_progress_text(output_dir, text):
    path = output_dir / "progress.txt"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)



class CompletedProgress:
    """Publish completed work at a wall-time cadence, never a timer heartbeat.

    Call only after a real control/render work item returns. Slow work is not
    falsely declared stalled by a fixed frame interval; a hung work item still
    produces no progress and remains subject to the watchdog.
    """
    def __init__(self, output_dir, *, interval_s=5., clock=time.monotonic):
        if interval_s <= 0:
            raise ValueError('Completed progress interval must be positive')
        self.output_dir = output_dir
        self.interval_s = interval_s
        self.clock = clock
        self.last_write = float('-inf')
        self.last_completed = -1

    def completed(self, step, text, *, force=False):
        if type(step) is not int or step < 0:
            raise ValueError('Completed progress requires a nonnegative integer step')
        if step <= self.last_completed:
            return False
        self.last_completed = step
        now = self.clock()
        if not force and now-self.last_write < self.interval_s:
            return False
        write_progress_text(self.output_dir, text)
        self.last_write = now
        return True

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
    if hasattr(fsm,'failure_code') and hasattr(fsm,'failure_from_stage'):
        from gr00t.rl.robot_control.stages import failure_stage_name
        codes=fsm.failure_code.detach().cpu().tolist()
        origins=fsm.failure_from_stage.detach().cpu().tolist()
        detected=getattr(fsm,'failure_detected_stage',fsm.failure_from_stage).detach().cpu().tolist()
        planning=getattr(fsm,'failure_is_planning',fsm.failure_code == -1).detach().cpu().tolist()
        seeds=getattr(fsm,'through_seeds',None)
        seeds=seeds.detach().cpu().tolist() if seeds is not None else [None]*len(stages)
        failures=[dict(env_id=i,seed=seeds[i],failure_code=int(codes[i]),
                       failure_stage=failure_stage_name(stage_enum,origins[i],codes[i],
                           initialization_codes=getattr(fsm,'initialization_failure_codes',())),
                       failure_detected_stage=stage_enum(int(detected[i])).name,
                       failure_phase=('initialization' if codes[i] in getattr(fsm,'initialization_failure_codes',())
                                      else 'planning' if planning[i] else 'execution'))
                  for i,stage in enumerate(stages)if int(stage)==int(stage_enum.FAILURE)]
        temporary=output_dir/'failures_live.json.tmp'
        temporary.write_text(json.dumps(dict(episode_step=episode_step,failures=failures))+'\n')
        temporary.replace(output_dir/'failures_live.json')
    write_progress_text(output_dir, "\n".join(lines) + "\n")
    return fsm.stage.detach().clone()
