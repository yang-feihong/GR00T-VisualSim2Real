"""Network sidecar adapted from visual AsyncVLAClient/WholebodyAdapter.

Upload, poll and execution-clock channels run off the simulation thread. Session-local
cancellation gates results before socket cleanup, including late responses.
"""

import queue
import threading
import time
from collections import deque

from .dagger_protocol import RuntimeProtocol


class AsyncModelClient:
    def __init__(self, client, *, execution_clock=None, decode=None):
        self.decode = decode
        self.client = client
        self.runtime = RuntimeProtocol(client, execution_clock) if execution_clock is not None else None
        self._ready_lock = threading.Lock()
        self._ready = False
        self.observations = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.pending = deque()
        self.sequence = -1
        self.error = None
        self.acknowledged = -1
        self.image_acknowledged = (-1, -1)
        self.sync_retry = False
        self.threads = [
            threading.Thread(target=target, daemon=True, name=name)
            for target, name in ((self._upload, "dagger-upload"), (self._poll, "dagger-poll"))
        ]
        if self.runtime is not None:
            self.threads.append(threading.Thread(target=self._clock, daemon=True,
                                                 name="dagger-clock"))
        for thread in self.threads:
            thread.start()

    def submit_latest(self, observation):
        self.submit_publication(observation, None)

    def submit_publication(self, observation, publication):
        observation = dict(observation, _publication=publication)
        try:
            self.observations.put_nowait(observation)
        except queue.Full:
            try:
                old = self.observations.get_nowait()
                if old.get('_publication') is not None:
                    old['_publication'].abort()
            except queue.Empty:
                pass
            self.observations.put_nowait(observation)

    def pop_latest(self):
        with self.lock:
            if self.error:
                raise RuntimeError(f"DAgger model service failed: {self.error}")
            if self.pending:
                return self.pending.popleft()
            chunk, self.latest = self.latest, None
            return chunk

    def _negotiate(self):
        with self._ready_lock:
            if not self._ready:
                if self.runtime is not None:
                    self.runtime.negotiate()
                self._ready = True

    def executed(self, sequence, index):
        if self.runtime is not None:
            self.runtime.executed(sequence, index)

    def _clock(self):
        sent_revision, sent_at = -1, 0.0
        while not self.stop.wait(0.02):
            if not self.runtime.active.is_set():
                continue
            snapshot = self.runtime.clock.snapshot()
            now = time.monotonic()
            if snapshot.revision == sent_revision and now - sent_at < 0.25:
                continue
            try:
                self.client.call("clock", clock=snapshot.wire())
                sent_revision, sent_at = snapshot.revision, now
            except Exception as exc:
                self._failed(exc)

    def _failed(self, exc):
        with self.lock:
            if not self.stop.is_set():
                self.error = f"{type(exc).__name__}: {exc}"
                self.latest = None
                self.pending.clear()
        self.stop.set()

    def _upload(self):
        while not self.stop.is_set():
            try:
                observation = self.observations.get(timeout=0.02)
            except queue.Empty:
                continue
            try:
                self._negotiate()
                observation = dict(observation)
                publication = observation.pop('_publication', None)
                samples = observation["samples"]
                observation["samples"] = [
                    sample
                    for sample in samples
                    if sample["step"] > self.acknowledged or sample is samples[-1]
                ]
                # Preserve intermediate camera samples as in WholebodyAdapter.
                frames = [frame for frame in observation["frames"]
                          if (frame["base_time_ns"], frame["wrist_time_ns"]) > self.image_acknowledged
                          or frame is observation["frames"][-1]]
                split = max(0, len(frames) - 3)
                for start in range(0, split, 4):
                    self.client.call("images", frames=frames[start : min(start + 4, split)])
                observation["frames"] = frames[split:]
                if (getattr(self.client, "mode", None) == "SYNC" and self.sync_retry
                        and (self.runtime is None or self.runtime.sync_ready())):
                    observation["infer"] = True
                if self.runtime is not None:
                    observation = self.runtime.observation(observation)
                if publication is not None:
                    try:
                        publication.wait(timeout=.05)
                    except threading.BrokenBarrierError:
                        pass
                result = self.client.call("observe", **observation)
                if self.runtime is not None:
                    self.runtime.acknowledged(observation, result)
                self.acknowledged = int(result["accepted_step"])
                if frames:
                    self.image_acknowledged = (frames[-1]["base_time_ns"], frames[-1]["wrist_time_ns"])
                if getattr(self.client, "mode", None) == "SYNC" and observation.get("infer", True):
                    self.sync_retry = result.get("inference_submitted") is False
            except Exception as exc:
                # Never retry an ambiguous observe delivery in the same epoch.
                self._failed(exc)

    def _poll(self):
        revision,polled_at=-1,0.
        while not self.stop.is_set():
            try:
                self._negotiate()
                if self.runtime is not None:
                    snapshot=self.runtime.clock.snapshot()
                    now=time.monotonic()
                    # Batch SDK callers poll once per execution tick. Avoid a
                    # wall-clock RPC storm while simulation/planning is slower.
                    sync_busy=(self.client.mode=='SYNC' and not self.runtime.sync_ready())
                    if sync_busy or (snapshot.revision==revision and now-polled_at<.25):
                        self.stop.wait(.005)
                        continue
                    revision,polled_at=snapshot.revision,now
                result = self.client.call("poll", after=self.sequence)
                chunk = self.runtime.received(result) if self.runtime is not None else result.get("chunk")
                if chunk is not None:
                    if self.decode is not None:
                        chunk = dict(chunk, _columns=self.decode(chunk))
                    with self.lock:
                        if not self.stop.is_set() and chunk["sequence"] > self.sequence:
                            self.sequence = chunk["sequence"]
                            if self.runtime is not None and self.runtime.model_owned:
                                self.pending.append(chunk)
                            else:
                                self.latest = chunk
            except Exception as exc:
                self._failed(exc)
            if not getattr(self.client, "result_wait_ms", 0):
                self.stop.wait(0.005)

    def close(self):
        self.stop.set()
        with self.lock:
            self.latest = None
            self.pending.clear()
        self.client.close()
        for thread in self.threads:
            thread.join(timeout=0.1)


def publish_observations(clients, observations, *, batch_size=8):
    """Reference independent sessions; align ready uploads in bounded groups.

    A late/cancelled row cannot impose a global environment barrier. Serialization
    remains at this network boundary; no physics or task state is evaluated here.
    """
    items=list(observations.items())
    for begin in range(0,len(items),batch_size):
        group=items[begin:begin+batch_size]
        publication=threading.Barrier(len(group)) if len(group)>1 else None
        for row,observation in group:
            worker=clients[row]
            if hasattr(worker,'submit_publication'):
                worker.submit_publication(observation,publication)
            else:
                worker.submit_latest(observation)
