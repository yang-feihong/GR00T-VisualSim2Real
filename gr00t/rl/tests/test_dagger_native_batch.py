"""Native batch framing, row failures, cancellation and clock refresh."""
import json
import threading
from types import SimpleNamespace as NS

import pytest

from gr00t.rl.data_collection.dagger_native_batch import NativeBatch
from gr00t.rl.data_collection.vla_reference.execution_clock import PublishedClock


class Transport:
    def __init__(self, mode):
        self.mode, self.session, self._route_token = mode, 'outer', 'route'
        self.timeout = .1
        self.capabilities = dict(native_batch='wholebody-batch-v1', max_sessions=None,
            runtime_rtc_parameters=True, execution_clock_format='execution-clock-v1',
            inference_timing_format='host-boundaries-v1', prepared_input_admission='latest-ready-v1')
        self.calls = []
        self.bad = None
        self.block = None
        self.entered = threading.Event()
    def negotiate(self): pass
    def call(self, op, **values):
        assert op == 'batch'
        self.calls.append(values)
        if self.block and values['batch_op'] == 'observe':
            self.entered.set()
            self.block.wait(2)
        return dict(results=[dict(version=2, session=r['session'], ok=r['session'] != self.bad,
            code='invalid_request', error='bad row', chunk=None) for r in values['requests']])
    def close(self): pass


def sessions(batch, count):
    result = []
    for _ in range(count):
        clock = PublishedClock(); clock.publish(1, 0, 1000)
        result.append(batch.start(clock))
    return result


@pytest.mark.parametrize('mode', ['SYNC', 'RTC'])
def test_fifty_sessions_share_one_batch_and_clock_heartbeat(mode):
    transport = Transport(mode); batch = NativeBatch(transport, lambda x: x)
    try:
        clients = sessions(batch, 50)
        for client in clients: client.runtime.negotiate()
        answer = batch.call('poll', {s: dict(after=-1, wait_ms=20) for s in clients})
        assert len(answer) == 50 and not any(isinstance(v, Exception) for v in answer.values())
        assert [c['batch_op'] for c in transport.calls] == ['clock', 'poll']
        assert all(len(c['requests']) == 50 for c in transport.calls)
        assert batch.wire_statistics() == {'clock': {50: 1}, 'poll': {50: 1}}
        assert all(r['wait_ms'] == 0 for r in transport.calls[-1]['requests'])
        assert len({s.session for s in clients}) == 50
        assert batch.thread.is_alive() and all(not hasattr(s, 'threads') for s in clients)
    finally: batch.close()


def test_bad_row_and_subset_restart_do_not_affect_other_sessions():
    transport = Transport('SYNC'); batch = NativeBatch(transport, lambda x: x)
    try:
        a, b = sessions(batch, 2); transport.bad = a.session
        answer = batch.call('observe', {a: {}, b: {}})
        assert isinstance(answer[a], Exception) and answer[b]['ok']
        a.close(); replacement = sessions(batch, 1)[0]
        assert replacement.session != a.session
        answer = batch.call('observe', {a: {}, b: {}, replacement: {}})
        assert isinstance(answer[a], Exception) and answer[b]['ok'] and answer[replacement]['ok']
    finally: batch.close()


@pytest.mark.parametrize('mode', ['SYNC', 'RTC'])
def test_frozen_clock_renews_fifty_leases_during_unconsumed_chunk(mode):
    transport = Transport(mode)
    renewed = threading.Event()
    renewed_sessions = set()
    original = transport.call

    def call(op, **values):
        answer = original(op, **values)
        if values['batch_op'] == 'clock':
            renewed_sessions.update(row['session'] for row in values['requests'])
            if len(renewed_sessions) == 50:
                renewed.set()
        return answer

    transport.call = call
    batch = NativeBatch(transport, lambda x: x)
    try:
        clients = sessions(batch, 50)
        for client in clients:
            client.runtime.negotiate()
            client.runtime.timing.results[1] = (0, 50, 0, 1)
            client.runtime.confirmation = dict(sequence=1, index=1)
            client.sequence = 1
            client.acknowledged = 0
            assert not client.runtime.sync_ready()
        assert renewed.wait(2), 'An unconsumed chunk must not stop lease heartbeats'
        heartbeats = [c for c in transport.calls if c['batch_op'] == 'clock']
        assert heartbeats
        assert all(r['clock']['step'] == 0 for c in heartbeats for r in c['requests'])
        assert all(c['batch_op'] in ('clock', 'poll') for c in transport.calls)
        assert all(client.sequence == 1 and not client.pending for client in clients)
    finally:
        batch.close()


def test_cancel_during_observe_discards_only_cancelled_row():
    transport = Transport('SYNC'); batch = NativeBatch(transport, lambda x: x)
    try:
        a, b = sessions(batch, 2); transport.block = threading.Event()
        answers = {}
        thread = threading.Thread(target=lambda: answers.update(batch.call('observe', {a: {}, b: {}})))
        thread.start(); assert transport.entered.wait(1)
        a.close(); transport.block.set(); thread.join(2)
        assert isinstance(answers[a], Exception) and answers[b]['ok']
    finally: batch.close()


def test_frame_split_and_oversized_row_are_local(monkeypatch):
    import gr00t.rl.data_collection.dagger_native_batch as native
    transport = Transport('SYNC'); batch = NativeBatch(transport, lambda x: x)
    try:
        a, b, c = sessions(batch, 3)
        monkeypatch.setattr(native, 'MAX_FRAME_BYTES', 650)
        result = batch.call('images', {a: dict(data='x'*250), b: dict(data='y'*250), c: dict(data='z'*1000)})
        assert result[a]['ok'] and result[b]['ok'] and isinstance(result[c], ValueError)
        assert len(transport.calls) == 2
        assert batch.wire_statistics()['images'] == {1: 2}
        for call in transport.calls:
            assert len(json.dumps(batch._message('images', call['requests']), separators=(',', ':')).encode()) <= 650
    finally: batch.close()


def test_uncertain_observe_is_never_retried():
    transport = Transport('SYNC'); batch = NativeBatch(transport, lambda x: x)
    try:
        a, b = sessions(batch, 2)
        def lost(op, **values):
            transport.calls.append(values)
            raise TimeoutError('delivery uncertain')
        transport.call = lost
        results = batch.call('observe', {a: {}, b: {}})
        assert all(isinstance(value, TimeoutError) for value in results.values())
        assert len(transport.calls) == 1
    finally: batch.close()


def test_reusable_scene_waits_for_inflight_release_and_stops_poll_thread():
    transport = Transport('SYNC')
    entered, unblock = threading.Event(), threading.Event()
    original = transport.call
    def call(op, **values):
        if values['batch_op'] == 'release':
            entered.set()
            assert unblock.wait(2)
        return original(op, **values)
    transport.call = call
    batch = NativeBatch(transport, lambda x: x)
    client = sessions(batch, 1)[0]
    client.close()
    assert entered.wait(1)
    result = []
    def close():
        try:
            batch.close(require_clean=True)
            result.append('clean')
        except Exception as error:
            result.append(error)
    closer = threading.Thread(target=close)
    closer.start()
    assert closer.is_alive()
    unblock.set(); closer.join(2)
    assert result == ['clean']
    assert client.release_complete.is_set() and not batch.thread.is_alive()


def test_failed_model_release_prevents_resident_scene_reuse():
    transport = Transport('SYNC'); batch = NativeBatch(transport, lambda x: x)
    client = sessions(batch, 1)[0]
    transport.bad = client.session
    client.close()
    assert client.release_complete.wait(1)
    with pytest.raises(RuntimeError, match='cannot be reused'):
        batch.close(require_clean=True)
    assert not batch.thread.is_alive()


def test_initial_observation_command_timestamps_increase_from_step_zero():
    # The service resamples action history by command source time. Clamping the
    # initial t-1 timestamp to zero makes the first two commands duplicates.
    from collections import deque
    import queue
    import numpy as np
    from gr00t.rl.data_collection.dagger_batch_io import BatchModelIO
    io = BatchModelIO.__new__(BatchModelIO)
    io.stopped = threading.Event(); io.lock = threading.RLock(); io.uploads = queue.Queue()
    worker = object(); io.clients = [worker]; io.generations = np.array([0]); io.frames = [deque()]
    io.owner = NS(image_clock=NS(timestamp=lambda step: 1000000000+step*20000000), write=lambda record: None)
    captured = {}
    def publish(values):
        captured.update(values); io.stopped.set()
    io.batch = NS(publish=publish)
    telemetry = {key: np.zeros((1, 2, size)) for key, size in (
        ('arm_position', 6), ('arm_velocity', 6), ('gripper_position', 1),
        ('leg_position', 12), ('leg_velocity', 12), ('base_roll_pitch_height', 3),
        ('base_twist', 6), ('base_pose', 3), ('ee_pose', 9),
        ('executed_base_velocity', 3), ('executed_ee_pose', 9), ('reset_joints', 6))}
    telemetry.update(step=np.array([[0, 1]]),kind=np.array([[-1, -1]]),
        sequence=np.array([[-1, -1]]),index=np.array([[0, 0]]),gripper_target=np.zeros((1, 2)))
    io.uploads.put((1,np.array([0]),np.array([0]),np.array([True]),telemetry,np.array([2]),{},'test'))
    io._dispatch()
    samples = captured[worker]['samples']
    assert samples[0]['command_sampled_ns'] < samples[1]['command_sampled_ns']
    assert all(s['sampled_ns']-s['command_sampled_ns'] == 20000000 for s in samples)
