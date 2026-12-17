"""Execution-time providers: local monotonic or asynchronously published time.

All RTC arithmetic uses this interface. Host monotonic time is used only for
transport freshness and diagnostics, never to extrapolate a published clock.
Readers take an immutable snapshot; no network, waiting, or publisher lock.
"""
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from threading import Lock
import time
import uuid

FORMAT = 'execution-clock-v1'


def _host_clock_id():
    try:
        return (Path('/proc/sys/kernel/random/boot_id').read_text().strip()
                + ':' + os.readlink('/proc/self/ns/time'))
    except OSError:
        return None


CLOCK_ID = _host_clock_id()


@dataclass(frozen=True)
class ClockSnapshot:
    clock_id: str
    kind: str
    epoch: int
    revision: int
    step: int
    time_ns: int
    paused: bool

    def wire(self):
        return dict(format=FORMAT, **asdict(self))

    @classmethod
    def parse(cls, value):
        fields = set(cls.__dataclass_fields__)
        if not isinstance(value, dict) or set(value) != fields | {'format'} or value['format'] != FORMAT:
            raise ValueError('Invalid execution clock snapshot format')
        result = cls(**{name:value[name] for name in fields})
        if (not isinstance(result.clock_id, str) or not 1 <= len(result.clock_id) <= 256
                or result.kind not in ('monotonic', 'published')
                or type(result.paused) is not bool
                or any(type(getattr(result, name)) is not int or getattr(result, name) < 0
                       for name in ('epoch', 'revision', 'step', 'time_ns'))):
            raise ValueError('Invalid execution clock identity/time')
        return result


class ExecutionClock:
    """Common callable provider used by both model and execution runtime."""
    def __call__(self):
        return self.now_ns()

    def now_ns(self):
        return self.snapshot().time_ns

    def ready(self):
        return not self.snapshot().paused

    def subscribe(self, callback):
        return lambda: None


class MonotonicClock(ExecutionClock):
    def __init__(self, *, clock_id=CLOCK_ID, clock_ns=time.monotonic_ns):
        # An unknown host identity gets a source-local domain, never a shared
        # "unknown" domain. It is replicated through the same clock protocol.
        if clock_id is None:
            clock_id = 'monotonic:' + uuid.uuid4().hex
        if not isinstance(clock_id, str) or not clock_id:
            raise ValueError('A monotonic execution clock requires a known identity')
        self.clock_id, self.clock_ns = clock_id, clock_ns

    def snapshot(self):
        now = self.clock_ns()
        return ClockSnapshot(self.clock_id, 'monotonic', 0, now, 0, now, False)

    def update(self, value):
        source = ClockSnapshot.parse(value)
        if source.clock_id != self.clock_id or source.kind != 'monotonic':
            raise ValueError('Execution clock identity is immutable')


class PublishedClock(ExecutionClock):
    """Single source owner advances time; readers can never advance it."""
    def __init__(self, *, clock_id=None):
        self.clock_id = clock_id or 'execution:' + uuid.uuid4().hex
        self._snapshot = ClockSnapshot(self.clock_id, 'published', 0, 0, 0, 0, True)
        self._writer = Lock()

    def snapshot(self):
        return self._snapshot

    def advance(self, epoch, step, hz, *, paused=False):
        if not math.isfinite(hz) or hz <= 0:
            raise ValueError('Execution clock frequency must be finite and positive')
        return self.publish(epoch, step, round(step*1e9/hz), paused=paused)

    def publish(self, epoch, step, time_ns, *, paused=False):
        with self._writer:
            previous = self._snapshot
            current = ClockSnapshot.parse(ClockSnapshot(self.clock_id, 'published', epoch,
                previous.revision+1, step, time_ns, paused).wire())
            if current.epoch < previous.epoch:
                raise ValueError('Old execution clock epoch')
            if current.epoch == previous.epoch and (current.step < previous.step or current.time_ns < previous.time_ns):
                raise ValueError('Execution clock regressed within its epoch')
            if (current.epoch, current.step, current.time_ns, current.paused) == (
                    previous.epoch, previous.step, previous.time_ns, previous.paused):
                return previous
            self._snapshot = current
            return current


class RemoteClock(ExecutionClock):
    """Latest-only replica. Updates run off the model thread, reads never wait."""
    def __init__(self, snapshot, *, stale_after_s=1., host_ns=time.monotonic_ns):
        if not math.isfinite(stale_after_s) or stale_after_s <= 0:
            raise ValueError('Clock freshness limit must be finite and positive')
        self._writer = Lock()
        self.host_ns = host_ns
        self.stale_after_ns = round(stale_after_s*1e9)
        self._state = None
        self._listeners = ()
        self.update(snapshot)

    def snapshot(self):
        return self._state[0]

    def ready(self):
        snapshot, received = self._state
        return not snapshot.paused and 0 <= self.host_ns()-received <= self.stale_after_ns

    def update(self, value):
        current = ClockSnapshot.parse(value)
        with self._writer:
            if self._state is not None:
                previous = self._state[0]
                if (current.clock_id, current.kind) != (previous.clock_id, previous.kind):
                    raise ValueError('Execution clock identity is immutable')
                if current.epoch < previous.epoch or current.revision < previous.revision:
                    # Clock and image uploads use independent channels. A
                    # delayed snapshot cannot rewind time or renew freshness.
                    return previous
                if current.revision == previous.revision and current != previous:
                    raise ValueError('Conflicting execution clock revision')
                if current.epoch == previous.epoch and (current.step < previous.step or current.time_ns < previous.time_ns):
                    raise ValueError('Execution clock regressed within its epoch')
            self._state = (current, self.host_ns())
        # Publication/notifications are off the model lane and outside the
        # writer lock. Ready transitions wake admission, never busy-poll it.
        for callback in self._listeners:
            callback()
        return current

    def subscribe(self, callback):
        with self._writer:
            self._listeners = (*self._listeners, callback)
        def unsubscribe():
            with self._writer:
                self._listeners = tuple(value for value in self._listeners if value is not callback)
        return unsubscribe


def model_clock(snapshot):
    """Same domain: direct local read. Other domains: the exact same RTC API."""
    source = ClockSnapshot.parse(snapshot)
    if source.kind == 'monotonic' and CLOCK_ID is not None and source.clock_id == CLOCK_ID:
        return MonotonicClock()
    return RemoteClock(snapshot)
