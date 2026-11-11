"""Latest-only upload/poll sidecar adapted from visual AsyncVLAClient.

The two network channels never run on the simulation thread. Session-local
cancellation gates results before socket cleanup, including late responses.
"""

import queue
import threading


class AsyncModelClient:
    def __init__(self, client):
        self.client = client
        self.observations = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.sequence = -1
        self.error = None
        self.acknowledged = -1
        self.threads = [
            threading.Thread(target=target, daemon=True, name=name)
            for target, name in ((self._upload, "dagger-upload"), (self._poll, "dagger-poll"))
        ]
        for thread in self.threads:
            thread.start()

    def submit_latest(self, observation):
        try:
            self.observations.put_nowait(observation)
        except queue.Full:
            try:
                self.observations.get_nowait()
            except queue.Empty:
                pass
            self.observations.put_nowait(observation)

    def pop_latest(self):
        with self.lock:
            if self.error:
                raise RuntimeError(f"DAgger model service failed: {self.error}")
            chunk, self.latest = self.latest, None
            return chunk

    def _failed(self, exc):
        with self.lock:
            if not self.stop.is_set():
                self.error = f"{type(exc).__name__}: {exc}"
                self.latest = None
        self.stop.set()

    def _upload(self):
        while not self.stop.is_set():
            try:
                observation = self.observations.get(timeout=0.02)
            except queue.Empty:
                continue
            try:
                observation = dict(observation)
                samples = observation["samples"]
                observation["samples"] = [
                    sample
                    for sample in samples
                    if sample["step"] > self.acknowledged or sample is samples[-1]
                ]
                # Preserve intermediate camera samples as in WholebodyAdapter.
                frames = observation["frames"]
                split = max(0, len(frames) - 3)
                for start in range(0, split, 4):
                    self.client.call("images", frames=frames[start : min(start + 4, split)])
                observation["frames"] = frames[split:]
                result = self.client.call("observe", **observation)
                self.acknowledged = int(result["accepted_step"])
            except Exception as exc:
                # Never retry an ambiguous observe delivery in the same epoch.
                self._failed(exc)

    def _poll(self):
        while not self.stop.is_set():
            try:
                chunk = self.client.call("poll", after=self.sequence).get("chunk")
                if chunk is not None:
                    with self.lock:
                        if not self.stop.is_set() and chunk["sequence"] > self.sequence:
                            self.sequence = chunk["sequence"]
                            self.latest = chunk
            except Exception as exc:
                self._failed(exc)
            self.stop.wait(0.005)

    def close(self):
        self.stop.set()
        with self.lock:
            self.latest = None
        self.client.close()
        for thread in self.threads:
            thread.join(timeout=0.1)
