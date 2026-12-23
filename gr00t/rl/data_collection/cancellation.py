"""Cooperative collection cancellation; publication uses the normal writers."""
from contextlib import contextmanager
import math
import os
import signal
import time


class CollectionCancelled(InterruptedError):
    exit_code = 130


class StopRequest:
    def __init__(self):
        self.details = None

    @property
    def requested(self):
        return self.details is not None

    def request(self, source, *, signum=None):
        if self.details is None:
            self.details = dict(reason='manual_abort', source=source,
                                signal=signum, requested_unix_s=time.time())

    def episode(self, stage, completed_steps):
        return dict(self.details, interrupted_stage=stage,
                    completed_control_steps=int(completed_steps))

    def raise_if_requested(self):
        if self.requested:
            raise CollectionCancelled('Collection manually aborted after publication')

    def install_signal_handlers(self):
        """Rearm after Kit startup without resetting an already latched stop."""
        return {sig: signal.signal(sig, lambda signum, frame: self.request('signal', signum=signum))
                for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}


_stop = StopRequest()


def get_stop_request():
    return _stop


def shutdown_grace_s():
    value = float(os.environ.get('COLLECTION_SHUTDOWN_GRACE_S', '300'))
    if not math.isfinite(value) or value <= 0:
        raise ValueError('COLLECTION_SHUTDOWN_GRACE_S must be positive')
    return value


@contextmanager
def collection_stop_signals():
    """Signals latch a request, never unwind an in-flight capture or writer."""
    global _stop
    previous = _stop
    _stop = StopRequest()
    current = _stop
    saved = current.install_signal_handlers()
    try:
        yield current
    finally:
        for sig, handler in saved.items():
            signal.signal(sig, handler)
        _stop = previous


def aborted_outcome(outcome, interruption):
    return {**outcome, 'execution_status': 'aborted', 'termination_reason': 'manual_abort',
            'terminal_success': None, 'task_success': None,
            'failure_reason': None, 'failure_stage': None, 'failure_detected_stage': None,
            'failure_phase': None, 'interruption': dict(interruption)}
