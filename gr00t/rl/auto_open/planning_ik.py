"""Replay the existing candidate IK math without per-operation host dispatch."""

import threading
from collections import OrderedDict

import torch

from gr00t.rl.robot_control.precision import planning_precision

from gr00t.rl.robot_control.kinematics import solve_b2z1_arm_ik as _solve_ik

_CACHE = OrderedDict()
_LOCK = threading.Lock()
_CAPTURE_STREAMS = {}
_MAX_GRAPHS = 1
_MAX_CAPTURE_CANDIDATES = 1024
_EAGER_BATCH_SIZE = 512
_MIN_CAPTURE_FREE_BYTES = 1024 ** 3


def _release_graphs():
    while _CACHE:
        _, evicted = _CACHE.popitem(last=False)
        evicted.done.synchronize()
        evicted.graph.reset()
        del evicted


def _eager_candidate_ik(inputs, iterations, damping):
    """Bound workspace for independent rows, retaining every IK iteration."""
    count = inputs[0].shape[0]
    outputs = []
    for begin in range(0, count, _EAGER_BATCH_SIZE):
        end = min(begin + _EAGER_BATCH_SIZE, count)
        chunk = tuple(value[begin:end] if value.ndim > 1 and value.shape[0] == count
                      else value for value in inputs)
        status = torch.zeros((), device=inputs[0].device, dtype=torch.bool)
        outputs.append(_solve_ik(*chunk, iterations=iterations, damping=damping,
                                 error_status=status))
        torch._assert_async(~status, "candidate IK linear solve failed during eager execution")
    return tuple(torch.cat(parts, dim=0) for parts in zip(*outputs, strict=True))


class _CandidateIKGraph:
    def __init__(self, inputs, iterations, damping):
        self.inputs = tuple(value.clone() for value in inputs)
        self.status = torch.zeros((), device=inputs[0].device, dtype=torch.bool)
        self.done = torch.cuda.Event()
        current = torch.cuda.current_stream(inputs[0].device)
        device = inputs[0].device
        if device not in _CAPTURE_STREAMS:
            _CAPTURE_STREAMS[device] = torch.cuda.Stream(device=device)
        stream = _CAPTURE_STREAMS[device]
        stream.wait_stream(current)

        def compute():
            self.status.zero_()
            return _solve_ik(
                *self.inputs,
                iterations=iterations,
                damping=damping,
                error_status=self.status,
            )

        with torch.cuda.stream(stream):
            compute()
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = compute()
        current.wait_stream(stream)
        self.done.record(current)

    def replay(self, inputs):
        stream = torch.cuda.current_stream(inputs[0].device)
        stream.wait_event(self.done)
        for target, value in zip(self.inputs, inputs, strict=True):
            target.copy_(value)
        self.graph.replay()
        outputs = tuple(value.clone() for value in self.outputs)
        torch._assert_async(
            ~self.status, "candidate IK linear solve failed during CUDA graph replay"
        )
        self.done.record(stream)
        return outputs


@planning_precision
def solve_candidate_ik(*inputs, iterations=80, damping=0.03):
    """Keep sampling, iteration count, clamping and acceptance exactly unchanged."""
    if not inputs[0].is_cuda or not inputs[0].numel():
        return _solve_ik(*inputs, iterations=iterations, damping=damping)
    key = (
        tuple((value.device, value.dtype, tuple(value.shape), value.stride()) for value in inputs),
        int(iterations),
        float(damping),
    )
    with _LOCK:
        entry = _CACHE.get(key)
        if entry is None:
            # Evict before capture: the old order briefly held a ninth private
            # graph pool. Large batches use the same independent-row math with
            # bounded eager workspaces instead of retaining a large graph pool.
            if len(_CACHE) >= _MAX_GRAPHS:
                _release_graphs()
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(inputs[0].device)
            if (inputs[0].shape[0] > _MAX_CAPTURE_CANDIDATES
                    or free < _MIN_CAPTURE_FREE_BYTES):
                return _eager_candidate_ik(inputs, iterations, damping)
            entry = _CandidateIKGraph(inputs, iterations, damping)
            _CACHE[key] = entry
        _CACHE.move_to_end(key)
        return entry.replay(inputs)
