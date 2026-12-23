"""Serialize completed episodes while the control thread runs unfinished rows.

The producer hands off CPU-owned EpisodeData once at an episode boundary. The
single worker uses the same standard DatasetWriter and acceptance rules as final
batch publication. It never reads a simulator, controller, or CUDA tensor.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, is_dataclass
from pathlib import Path
import json
import threading
import time

from .episode import atomic_json


def _require_cpu(value, path='episode'):
    if hasattr(value, 'device') and getattr(value.device, 'type', 'cpu') != 'cpu':
        raise ValueError(f'{path} must be materialized on CPU before publication')
    if is_dataclass(value):
        for field in fields(value):
            _require_cpu(getattr(value, field.name), f'{path}.{field.name}')
    elif isinstance(value, dict):
        for key, item in value.items():
            _require_cpu(item, f'{path}.{key}')
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _require_cpu(item, f'{path}[{index}]')


class TerminalEpisodeWriter:
    """One FIFO write per seed; no disk queue waits in submit/poll.

    At most one job per seed is retained. The caller transfers ownership of the
    completed CPU episode and metadata: they must not be mutated after submit.
    Publication errors propagate at the next control poll or final close.
    """
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='terminal-episode')
        self.pending = {}
        self.closed = False
        self._event_lock = threading.Lock()

    def _event(self, seed, event, **values):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        record = dict(seed=int(seed), event=event, unix_s=time.time(), **values)
        with self._event_lock:
            with (self.output_dir/'terminal_publications.jsonl').open('a') as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')

    def poll(self):
        for future in self.pending.values():
            if future.done():
                future.result()

    def submit(self, seed, episode, *, dataset_dir, writer_kwargs=None,
               summary_path=None, summary=None, interruption=None):
        if self.closed:
            raise RuntimeError('terminal episode writer is closed')
        self.poll()
        if seed in self.pending:
            raise ValueError(f'episode seed {seed} was already submitted')
        writer_kwargs = dict(writer_kwargs or {})
        if interruption is not None:
            from .cancellation import aborted_outcome
            episode.outcome = aborted_outcome(episode.outcome, interruption)
            episode.acceptance_reasons = tuple(dict.fromkeys((*episode.acceptance_reasons, 'manual_abort')))
            if summary is not None:
                summary = {**summary, 'execution_status': 'aborted', 'termination_reason': 'manual_abort',
                           'success': None, 'full_workflow_success': None,
                           'failure': None, 'failed_stage': None, 'failure_detected_stage': None, 'failure_phase': None,
                           'interruption': dict(interruption)}
        _require_cpu(episode)
        _require_cpu(writer_kwargs, 'writer_kwargs')
        _require_cpu(summary, 'summary')
        self._event(seed, 'queued', dataset=str(dataset_dir), frames=len(episode.action))

        def write():
            from .dataset import DatasetWriter
            started = time.monotonic()
            self._event(seed, 'writing')
            try:
                writer = DatasetWriter(dataset_dir, **writer_kwargs)
                writer.write_episode(episode)
                report = writer.finalize()
                if summary_path is not None:
                    result = {**(summary or {}), 'data_collection': dict(
                        dataset=str(dataset_dir), accepted_episodes=report['accepted_episodes'],
                        quarantined_episodes=report['quarantined_episodes'])}
                    atomic_json(summary_path, result)
                self._event(seed, 'published', seconds=time.monotonic()-started,
                            accepted=report['accepted_episodes'],
                            quarantined=report['quarantined_episodes'])
                return report
            except BaseException as error:
                self._event(seed, 'failed', error=f'{type(error).__name__}: {error}')
                raise

        self.pending[seed] = self.pool.submit(write)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            for future in self.pending.values():
                future.result()
        finally:
            self.pool.shutdown(wait=True)
