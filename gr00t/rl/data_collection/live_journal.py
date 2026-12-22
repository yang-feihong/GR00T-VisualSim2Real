"""Task-independent incremental diagnostics, separate from accepted episode data.

Only complete, atomically published chunks are readable. No pickle, compression,
fsync per frame, or simulator access in the background worker.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import threading
import time
import uuid

import numpy as np

from .episode import atomic_json, json_value

_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix='collection-journal')
_SLOTS = threading.BoundedSemaphore(8)


def _array(values):
    # Snapshot before handing data to the worker; never retain mutable simulator
    # tensors. Stack on the device once per column/chunk, then transfer once.
    if values and hasattr(values[0], 'detach'):
        import torch
        return torch.stack(values).detach().cpu().numpy().copy()
    result = np.asarray(values)
    if result.dtype.hasobject:
        result = np.asarray([json.dumps(json_value(v), allow_nan=False) for v in values])
    return result.copy()


class LiveJournal:
    """Append-only column buffers checkpointed by frame count or wall time.

    All columns may have independent lengths (e.g. sparse optional diagnostics).
    Records such as contact dictionaries are JSON strings, with encoding declared
    in the chunk index. The reader decodes them without executable deserialization.
    """
    def __init__(self, root, *, metadata=None, frames=50, seconds=5., enabled=None):
        self.enabled = (os.environ.get('COLLECTION_LIVE_JOURNAL', '1') != '0'
                        if enabled is None else enabled) and root is not None
        self.root = Path(root) / uuid.uuid4().hex if self.enabled else None
        self.metadata = dict(metadata or {})
        self.frames, self.seconds = frames, seconds
        self.offsets, self.entries, self.pending = {}, [], []
        self.last_frame, self.last_time = 0, time.monotonic()
        self.closed = False
        if self.enabled:
            atomic_json(self.root/'index.json', self._index(False))

    def _index(self, closed):
        return dict(schema='collection_live_journal_v1', metadata=self.metadata,
                    closed=closed, chunks=list(self.entries),
                    note='diagnostic recording only; not acceptance or training publication')

    def _check(self):
        remaining = []
        for future in self.pending:
            if future.done():
                future.result()  # Propagate I/O errors; never silently lose traces.
            else:
                remaining.append(future)
        self.pending = remaining

    def checkpoint(self, buffers, frame_count, *, force=False, metadata=None):
        if not self.enabled:
            return
        if self.closed:
            raise RuntimeError('live journal is closed')
        self._check()
        now = time.monotonic()
        if not force and frame_count-self.last_frame < self.frames and now-self.last_time < self.seconds:
            return
        columns, ranges, encodings = {}, {}, {}
        for name, values in buffers.items():
            start, end = self.offsets.get(name, 0), len(values)
            if end < start:
                raise ValueError(f'journal column shrank: {name}')
            if end == start:
                continue
            selected = values[start:end]
            if isinstance(selected[0], dict):
                columns[name] = np.asarray([json.dumps(json_value(v), allow_nan=False) for v in selected])
                encodings[name] = 'json'
            else:
                columns[name] = _array(selected)
            ranges[name] = [start, end]
        if not columns and not metadata:
            return
        # Bound queued memory. A saturated disk applies backpressure instead of
        # losing records or allowing unbounded background allocations.
        _SLOTS.acquire()
        entry = dict(file=f'chunk_{len(self.entries):06d}.npz', frame_end=frame_count,
                     ranges=ranges, encodings=encodings, metadata=json_value(metadata or {}))
        self.entries.append(entry)
        index = self._index(False)
        previous = self.pending[-1] if self.pending else None
        def write():
            try:
                if previous is not None:
                    previous.result()
                target = self.root / entry['file']
                temporary = target.with_suffix('.pending')
                with temporary.open('wb') as stream:
                    np.savez(stream, **columns)
                temporary.replace(target)
                atomic_json(self.root/'index.json', index)
            finally:
                _SLOTS.release()
        try:
            self.pending.append(_POOL.submit(write))
        except BaseException:
            _SLOTS.release()
            raise
        self.offsets.update({key: bounds[1] for key, bounds in ranges.items()})
        self.last_frame, self.last_time = frame_count, now

    def close(self, buffers, frame_count):
        if not self.enabled or self.closed:
            return
        self.checkpoint(buffers, frame_count, force=True)
        for future in self.pending:
            future.result()
        atomic_json(self.root/'index.json', self._index(True))
        self.pending.clear()
        self.closed = True


def read_live_journal(root):
    """Read one published snapshot while collection is running; ignore .pending."""
    root = Path(root)
    index = json.loads((root/'index.json').read_text())
    columns = {}
    for entry in index['chunks']:
        with np.load(root/entry['file'], allow_pickle=False) as chunk:
            for name in chunk.files:
                values = chunk[name]
                columns.setdefault(name, []).extend(
                    [json.loads(v) for v in values] if entry['encodings'].get(name) == 'json'
                    else list(values))
    return index, columns


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Inspect a running diagnostic journal (index.json parent directory)')
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    index, columns = read_live_journal(args.root)
    print(json.dumps(dict(index=index, columns={k: len(v) for k, v in columns.items()}), indent=2))
