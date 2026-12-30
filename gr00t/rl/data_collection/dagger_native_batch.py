"""Native wholebody-batch-v1 network boundary (reference b305fd6).

One transport and one polling thread per collection rank. Loops here serialize
independent wire sessions; task decisions and action application stay tensorized.
JSON envelopes, row isolation, frame splitting and clock heartbeats follow
common/wholebody_batch_client.py in vla_wholebody_closed_loop.
"""
from gr00t.rl.startup_timing import startup_phase
from collections import deque
import json
import threading
import time
import uuid

from .dagger_protocol import RuntimeProtocol
from .dagger_transport import MAX_FRAME_BYTES
from .scene_retirement import SceneRetirementRequired


class NativeSession:
    def __init__(self, owner, clock):
        self.owner = owner
        self.session = uuid.uuid4().hex
        self.mode = owner.transport.mode
        self.closed = False
        self.release_complete = threading.Event()
        self.release_error = None
        self.runtime = RuntimeProtocol(self, clock)
        self.client = self
        self.pending = deque()
        self.sequence = -1
        self.acknowledged = -1
        self.image_acknowledged = (-1, -1)
        self.sync_retry = False
        self.error = None
        self.revision = -1
        self.polled_at = 0.
        self.lock = threading.RLock()

    @property
    def capabilities(self):
        return self.owner.transport.capabilities

    def negotiate(self):
        self.owner.negotiate()

    def executed(self, sequence, index):
        self.runtime.executed(sequence, index)

    def pop_latest(self):
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            return self.pending.popleft() if self.pending else None

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.pending.clear()
        self.owner.release(self)


class NativeBatch:
    def __init__(self, transport, decode):
        self.transport, self.decode = transport, decode
        self.sessions = set()
        self.releases = set()
        self.releasing = set()
        self.release_errors = []
        self.lock = threading.RLock()
        self.wire_row_histograms = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._poll, name='dagger-native-batch', daemon=True)
        self.thread.start()

    @startup_phase('model.negotiate_capabilities')
    def negotiate(self):
        self.transport.negotiate()
        if self.transport.capabilities.get('native_batch') != 'wholebody-batch-v1':
            raise RuntimeError('Model service requires native wholebody-batch-v1')

    def wire_statistics(self):
        with self.lock:
            return {op: dict(counts) for op, counts in self.wire_row_histograms.items()}

    def start(self, clock):
        session = NativeSession(self, clock)
        with self.lock:
            self.sessions.add(session)
        return session

    def release(self, session):
        with self.lock:
            self.sessions.discard(session)
            self.releases.add(session)

    def _message(self, op, requests):
        message = dict(version=2, session=self.transport.session, op='batch', batch_op=op,
                       mode=self.transport.mode, client=dict(kind='simulation'), requests=requests)
        if self.transport._route_token is not None:
            message['route'] = self.transport._route_token
        return message

    def _segments(self, op, messages, errors):
        base = len(json.dumps(self._message(op, []), separators=(',', ':')).encode())
        group, size = [], base
        for session, row in messages:
            try:
                row_size = len(json.dumps(row, allow_nan=False, separators=(',', ':')).encode()) + 1
                if base + row_size > MAX_FRAME_BYTES:
                    raise ValueError('One environment exceeds wholebody frame limit')
            except (ValueError, TypeError) as exc:
                errors[session] = exc
                continue
            if group and size + row_size > MAX_FRAME_BYTES:
                yield group
                group, size = [], base
            group.append((session, row))
            size += row_size
        if group:
            yield group

    @startup_phase('model.network_call')
    def call(self, op, rows):
        if not rows:
            return {}
        results = {}
        try:
            self.negotiate()
        except Exception as exc:
            return {session: exc for session in rows}
        if op == 'poll':
            # Refresh transport liveness while simulation waits, without
            # inventing execution steps or advancing simulation timestamps.
            clocks = {s: dict(clock=s.runtime.clock.snapshot().wire()) for s in rows
                      if not s.closed and s.runtime.clock_negotiated}
            results.update({s: v for s, v in self.call('clock', clocks).items()
                            if isinstance(v, Exception)})
        messages = []
        for session, values in rows.items():
            if session in results:
                continue
            if session.closed and op != 'release':
                results[session] = RuntimeError('Environment session cancelled')
                continue
            row = dict(values, version=2, session=session.session, op=op,
                       mode=session.mode, client=dict(kind='simulation'))
            if op == 'poll':
                row['wait_ms'] = 0
                if session.capabilities.get('inference_timing_format') == 'host-boundaries-v1':
                    row['timing_format'] = 'host-boundaries-v1'
            messages.append((session, row))
        for segment in self._segments(op, messages, results):
            with self.lock:
                counts = self.wire_row_histograms.setdefault(op, {})
                counts[len(segment)] = counts.get(len(segment), 0) + 1
            try:
                response = self.transport.call('batch', batch_op=op, requests=[r for _, r in segment])
                answers = response.get('results')
                if not isinstance(answers, list) or len(answers) != len(segment):
                    raise ValueError('Invalid native batch response size')
                # Validate the complete envelope before accepting any result.
                for (session, request), answer in zip(segment, answers):
                    if (not isinstance(answer, dict) or answer.get('version') != 2
                            or answer.get('session') != request['session']):
                        raise ValueError('Native batch row identity mismatch')
                for (session, _), answer in zip(segment, answers):
                    if session.closed and op != 'release':
                        results[session] = RuntimeError('Discarded cancelled environment response')
                    elif not answer.get('ok'):
                        results[session] = RuntimeError(f"{answer.get('code')}: {answer.get('error')}")
                    else:
                        results[session] = answer
            except Exception as exc:
                # Never retry uncertain observe delivery. All affected rows
                # return to expert; other frame segments remain independent.
                results.update({s: exc for s, _ in segment})
        return results

    def _failed(self, session, exc):
        with session.lock:
            if not session.closed:
                session.error = f'{type(exc).__name__}: {exc}'
                session.pending.clear()
        session.close()

    def publish(self, observations):
        observations = {s: dict(v) for s, v in observations.items() if not s.closed}
        histories, values = {}, {}
        for session, value in observations.items():
            try:
                session.runtime.negotiate()
                samples = value['samples']
                value['samples'] = [s for s in samples if s['step'] > session.acknowledged or s is samples[-1]]
                frames = value['frames']
                frames = [f for f in frames if (f['base_time_ns'], f['wrist_time_ns']) > session.image_acknowledged
                          or f is frames[-1]]
                split = max(0, len(frames)-3)
                histories[session] = deque(frames[:split])
                value['frames'] = frames[split:]
                if session.mode == 'SYNC' and session.sync_retry and session.runtime.sync_ready():
                    value['infer'] = True
                values[session] = value
            except Exception as exc:
                self._failed(session, exc)
        while any(histories.values()):
            rows = {s: dict(frames=[history.popleft() for _ in range(min(4, len(history)))])
                    for s, history in histories.items() if history and not s.closed}
            if not rows:
                break
            for session, result in self.call('images', rows).items():
                if isinstance(result, Exception):
                    self._failed(session, result)
        bound = {}
        for session, value in values.items():
            if session.closed:
                continue
            try:
                bound[session] = session.runtime.observation(value)
            except Exception as exc:
                self._failed(session, exc)
        for session, result in self.call('observe', bound).items():
            if isinstance(result, Exception):
                self._failed(session, result)
                continue
            with session.lock:
                if session.closed:
                    continue
                value = bound[session]
                session.runtime.acknowledged(value, result)
                session.acknowledged = int(result['accepted_step'])
                if value['frames']:
                    frame = value['frames'][-1]
                    session.image_acknowledged = (frame['base_time_ns'], frame['wrist_time_ns'])
                if session.mode == 'SYNC' and value.get('infer', True):
                    session.sync_retry = result.get('inference_submitted') is False

    def _poll(self):
        while not self.stop.wait(.005):
            with self.lock:
                sessions, releases = list(self.sessions), self.releases
                self.releases = set()
                self.releasing.update(releases)
            if releases:
                try:
                    answers = self.call('release', {s: {} for s in releases})
                    for s in releases:
                        answer = answers.get(s)
                        if isinstance(answer, Exception) or not isinstance(answer, dict) or not answer.get('ok'):
                            s.release_error = str(answer)
                except Exception as error:
                    for s in releases:
                        s.release_error = str(error)
                finally:
                    for s in releases:
                        s.release_complete.set()
                    with self.lock:
                        self.release_errors.extend(s.release_error for s in releases if s.release_error is not None)
                        self.releasing.difference_update(releases)
            rows = {}
            now = time.monotonic()
            for session in sessions:
                if session.closed or session.acknowledged < 0:
                    continue
                snapshot = session.runtime.clock.snapshot()
                # Polling also publishes the unchanged execution clock. Keep
                # that heartbeat during a SYNC chunk and slow rendering, so
                # the service lease remains live while simulation time pauses.
                # Only observation submission is gated by sync_ready().
                if snapshot.revision == session.revision and now-session.polled_at < .05:
                    continue
                session.revision, session.polled_at = snapshot.revision, now
                rows[session] = dict(after=session.sequence)
            for session, result in self.call('poll', rows).items():
                try:
                    if isinstance(result, Exception):
                        raise result
                    chunk = session.runtime.received(result)
                    if chunk is not None:
                        chunk = dict(chunk, _columns=self.decode(chunk))
                        with session.lock:
                            if not session.closed and chunk['sequence'] > session.sequence:
                                session.sequence = chunk['sequence']
                                if not session.runtime.model_owned:
                                    session.pending.clear()
                                session.pending.append(chunk)
                except Exception as exc:
                    self._failed(session, exc)

    def close(self, *, require_clean=False):
        with self.lock:
            sessions = list(self.sessions | self.releases | self.releasing)
        for session in sessions:
            session.close()
        deadline = time.monotonic()+min(self.transport.timeout+1, 3.)
        for session in sessions:
            session.release_complete.wait(max(0, deadline-time.monotonic()))
        self.stop.set()
        self.transport.close()
        self.thread.join(timeout=1.)
        if require_clean and (self.thread.is_alive() or self.release_errors or any(
                not session.release_complete.is_set() or session.release_error is not None for session in sessions)):
            details = '; '.join(self.release_errors)
            raise SceneRetirementRequired('DAgger model sessions did not finish releasing; resident scene cannot be reused'
                                         + (': ' + details if details else ''))
