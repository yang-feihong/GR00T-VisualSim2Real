"""Row-observation bridge to the reference wholebody runtime contract.

The clock and RTC estimator are unmodified reference implementations. Request
construction and result checks follow WholebodyAdapter.submit/_observe/poll;
model input assembly and action decoding remain on the remote service.
"""

import threading

from .vla_reference.rtc_timing import RTCTiming


class RuntimeProtocol:
    def __init__(self, client, clock):
        self.client, self.clock = client, clock
        self.lock = threading.RLock()
        self.timing = RTCTiming()
        self.timing.reset(1)
        self.model_owned = False
        self.clock_negotiated = False
        self.confirmation = dict(sequence=-1, index=0)
        self.applied = (-1, 0)
        self.active = threading.Event()

    def negotiate(self):
        self.client.negotiate()
        caps = self.client.capabilities
        if caps.get("runtime_rtc_parameters") is not True:
            raise RuntimeError("Model service must support runtime_rtc_parameters")
        self.clock_negotiated = (
            caps.get("execution_clock_format") == "execution-clock-v1"
            and caps.get("inference_timing_format") == "host-boundaries-v1"
        )
        self.model_owned = self.client.mode == "RTC" and self.clock_negotiated
        if self.model_owned and caps.get("prepared_input_admission") != "latest-ready-v1":
            raise RuntimeError("Model-owned RTC requires latest-ready-v1")
        # The old runtime-owned RTC path is still supported by the reference
        # service; it uses the same RTCTiming estimator in this execution clock.

    def executed(self, sequence, index):
        """Called after the execution layer has published the target."""
        with self.lock:
            now = self.clock.now_ns()
            self.confirmation = dict(sequence=int(sequence), index=int(index))
            if sequence >= 0 and index > 0 and sequence != self.applied[0]:
                self.applied = (int(sequence), now)
                self.timing.applied(1, int(sequence), now)

    def observation(self, observation):
        """Bind live feedback after blocking image-history RPCs, as the SDK does."""
        values = dict(observation)
        epoch, step = values["epoch"], values["source_step"]
        with self.lock:
            confirmation = dict(self.confirmation)
            if self.model_owned:
                rtc = dict(reference_sequence=-1, reference_offset=0,
                           delay_steps=0, execution_horizon=0)
                sequence, index = confirmation["sequence"], confirmation["index"]
                applied_ns = self.applied[1]
                if self.applied[0] != sequence or sequence < 0 or index == 0:
                    sequence, index, applied_ns = -1, 0, 0
                values.update(preparation_only=True, model_owned_rtc=True,
                    runtime_clock_id=self.clock.snapshot().clock_id,
                    model_execution_confirmation=dict(sequence=sequence, index=index,
                                                      applied_ns=applied_ns))
                request_id = 0  # Preparation ACK is not a runtime submission.
            else:
                if (self.client.mode == "RTC" and not self.timing.can_submit_rtc(
                        epoch, step, self.applied[0])):
                    values["infer"] = False
                request_id = self.timing.submitted(epoch, step, self.clock.now_ns())
                source_ns = values["samples"][-1]["sampled_ns"]
                rtc = self.timing.parameters(epoch, step, source_ns,
                                             self.clock.now_ns(), self.client.mode)
            values.update(request_id=request_id, rtc=rtc,
                          execution_confirmation=confirmation)
            if self.clock_negotiated:
                values["execution_clock"] = self.clock.snapshot().wire()
        return values

    def sync_ready(self):
        with self.lock:
            if not self.timing.results:
                return True
            sequence = next(reversed(self.timing.results))
            _, horizon, _, _ = self.timing.results[sequence]
            return (self.confirmation["sequence"] == sequence
                    and self.confirmation["index"] >= horizon)

    def acknowledged(self, values, result):
        with self.lock:
            if not self.model_owned and result.get("inference_submitted") is False:
                self.timing.rejected(values["epoch"], values["request_id"])
        if self.clock_negotiated:
            self.active.set()

    def received(self, result):
        chunk = result.get("chunk")
        if chunk is None:
            return None
        with self.lock:
            epoch, sequence = int(chunk["epoch"]), int(chunk["sequence"])
            if epoch != self.timing.epoch:
                raise ValueError("Model result belongs to another control epoch")
            if sequence in self.timing.results:
                return chunk
            received_ns = self.clock.now_ns()
            if self.model_owned:
                previous = next(reversed(self.timing.results), None)
                reference = int(chunk["inference_timing"]["rtc_reference_sequence"])
                if previous is None:
                    if reference != -1:
                        raise ValueError("First model result used an unknown predecessor")
                elif reference != previous:
                    source, horizon, _, _ = self.timing.results[previous]
                    if reference != -1 or int(chunk["source_step"]) < source + horizon:
                        raise ValueError("Model-owned RTC skipped its immediate predecessor")
                execution = result["execution_timing"]
                source = self.clock.snapshot()
                if (execution["clock_id"] != source.clock_id
                        or execution["clock_epoch"] != source.epoch
                        or not execution["started_ns"] <= execution["generated_ns"] <= received_ns):
                    raise ValueError("Model result execution clock identity/time mismatch")
                self.timing.requests[int(chunk["request_id"])] = (
                    int(chunk["source_step"]), int(execution["started_ns"]))
            self.timing.received(epoch, int(chunk["request_id"]), int(chunk["source_step"]),
                sequence, len(chunk["targets"]), received_ns, int(chunk["rtc_execution_horizon"]))
            record = self.timing.results.get(sequence)
            if record is None:
                raise ValueError("Model result does not match an issued runtime request")
            chunk["inference_seconds"] = max(0, received_ns - record[2]) / 1e9
        return chunk
