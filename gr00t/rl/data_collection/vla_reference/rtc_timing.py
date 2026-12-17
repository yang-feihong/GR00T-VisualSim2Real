"""Runtime-owned RTC prediction, entirely in the execution clock domain."""
from collections import OrderedDict, deque
import math
from statistics import median


class RTCTiming:
    def __init__(self, window=16, hz=50):
        self.window, self.hz = window, hz
        self.epoch = None
        self.requests = OrderedDict()
        self.results = OrderedDict()
        self.receipts = deque(maxlen=window)
        self.completed = deque(maxlen=window)
        self.last_applied = -1
        self.next_request = 0

    def reset(self, epoch):
        self.epoch = epoch
        self.requests.clear()
        self.results.clear()
        self.receipts.clear()
        self.completed.clear()
        self.last_applied = -1
        self.next_request = 0

    def submitted(self, epoch, source_step, now_ns):
        if self.epoch is None or epoch > self.epoch:
            self.reset(epoch)
        if epoch != self.epoch:
            raise ValueError('Old runtime RTC epoch')
        request_id=self.next_request
        self.next_request+=1
        self.requests[request_id]=(source_step,now_ns)
        while len(self.requests) > self.window * 4:
            self.requests.popitem(last=False)
        return request_id

    def received(self, epoch, request_id, source_step, sequence, horizon, now_ns, execution_horizon):
        if epoch != self.epoch or sequence in self.results:
            return
        request = self.requests.pop(request_id, None)
        if request is None or request[0] != source_step or now_ns < request[1]:
            return
        sent=request[1]
        self.results[sequence] = (source_step, horizon, sent, execution_horizon)
        self.receipts.append(now_ns - sent)
        while len(self.results) > self.window * 4:
            self.results.popitem(last=False)

    def rejected(self, epoch, request_id):
        if epoch == self.epoch:
            self.requests.pop(request_id,None)

    def can_submit_rtc(self, epoch, source_step, applied_sequence):
        """Never prepare a successor while its predecessor is still unresolved.

        Receipt alone is insufficient: the executor must have adopted the last
        result. Otherwise two predictions are guided against the same old plan
        but installed consecutively, so neither constrains their actual splice.
        Expired, never-installed results must not permanently block recovery.
        """
        if epoch != self.epoch:
            return True
        if self.requests:
            return False
        if not self.results:
            return True
        sequence = next(reversed(self.results))
        reference_step, horizon, _, _ = self.results[sequence]
        return applied_sequence == sequence or source_step >= reference_step + horizon

    def applied(self, epoch, sequence, now_ns):
        if epoch != self.epoch or sequence <= self.last_applied:
            return
        record = self.results.get(sequence)
        if record is None or now_ns < record[2]:
            return
        self.completed.append(now_ns - record[2])
        self.last_applied = sequence

    def parameters(self, epoch, source_step, source_ns, now_ns, mode):
        result = dict(reference_sequence=-1, reference_offset=0, delay_steps=0, execution_horizon=0)
        if mode != 'RTC' or epoch != self.epoch or not self.results:
            return result
        sequence = next(reversed(self.results))
        reference_step, horizon, _, soft_horizon = self.results[sequence]
        offset = source_step - reference_step
        if offset < 0:
            raise ValueError('RTC observation predates the selected output')
        remaining = horizon - offset
        if remaining <= 0:
            return result
        samples = self.completed or self.receipts
        future_ns = median(samples) if samples else 0
        delay = min(remaining, max(0, math.floor((max(0, now_ns-source_ns)+future_ns)*self.hz/1e9+.5)))
        return dict(reference_sequence=sequence, reference_offset=offset,
                    delay_steps=delay, execution_horizon=min(remaining, max(soft_horizon, delay)))
