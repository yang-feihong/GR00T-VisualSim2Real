"""One append-only planning record for all tasks and all stage planners.

Producers describe candidate parameters, named checks and a selection rule using
record_search(). Recording only clones device tensors; host transfer is deferred
until collection ends. There are no task/stage-specific serialization methods.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import numpy as np

_ACTIVE = ContextVar("planning_record", default=None)
_ROWS = ContextVar("planning_rows", default=None)


def snapshot(value):
    if hasattr(value, "detach"):
        return value.detach().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {k: snapshot(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [snapshot(v) for v in value]
    return value


def host(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if isinstance(value, dict):
        return {k: host(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [host(v) for v in value]
    return value


def row_value(value, index, count):
    if isinstance(value, np.ndarray) and value.ndim and value.shape[0] == count:
        result = value[index]
        return result.item() if result.ndim == 0 else result
    if isinstance(value, dict):
        return {k: row_value(v, index, count) for k, v in value.items()}
    if isinstance(value, list):
        return [row_value(v, index, count) for v in value]
    return value


@contextmanager
def recording_rows(rows):
    """Bind a sub-batch when a planner filters its initial request rows."""
    token = _ROWS.set(rows)
    try:
        yield
    finally:
        _ROWS.reset(token)


@contextmanager
def recording_subset(indices):
    """Map local planner partitions back to the current absolute request rows."""
    owners = _ROWS.get()
    if owners is None:
        yield
    else:
        with recording_rows(owners[indices]):
            yield


def _append(kind, payload, rows):
    active = _ACTIVE.get()
    if active is None:
        return
    rows = rows if rows is not None else _ROWS.get()
    if rows is None:
        rows = active["rows"]
    record = (kind, snapshot(rows), snapshot(payload))
    active["records"].append(record)
    from gr00t.rl.resource_trace import get_trace, cuda_storage_bytes
    if get_trace() is not None:
        active['_retained_cuda_bytes'] = active.get('_retained_cuda_bytes', 0) + cuda_storage_bytes(record)


def record_search(*, parameters, checks, selected_index, policy, scores=None,
                  evaluated=None, candidate_ids=None, rows=None, constraints=None):
    """Record a [batch,candidate,...] bank, including rejected/unchecked candidates.

    checks are named boolean arrays; evaluated masks distinguish unchecked from
    rejected candidates. selected_index is -1 when nothing is selected. Sparse
    filtering rounds are separate banks linked by candidate_ids, never renumbered
    without preserving the original IDs. Units belong in parameter/metric names.
    """
    if _ACTIVE.get() is None:
        return
    # Shape checks use tensor metadata only; no GPU synchronization.
    owners = rows if rows is not None else _ROWS.get()
    expected = len(owners)
    if getattr(selected_index, "shape", ()) != (expected,):
        raise ValueError("selected_index must have one value per planning request")
    count = None
    for key, value in {**parameters, **checks, **(scores or {})}.items():
        if not hasattr(value, "shape") or len(value.shape) < 2 or value.shape[0] != expected:
            raise ValueError(f"candidate field {key} must have [batch,candidate,...] shape")
        if count is None:
            count = value.shape[1]
        if value.shape[1] != count:
            raise ValueError(f"candidate field {key} has a different candidate count")
    _append("searches", {"parameters": parameters, "checks": checks,
                        "constraints": constraints or {},
                        "evaluated": evaluated or {}, "scores": scores or {},
                        "candidate_ids": candidate_ids, "selected_index": selected_index,
                        "policy": policy}, rows)


def record_trajectory(*, channels, lengths, accepted, rows=None, label="command"):
    """Store the actual selected nominal command path, separate from execution."""
    _append("trajectories", {"label": label, "channels": channels,
                            "length": lengths, "accepted": accepted}, rows)


class PlanningJournal:
    def __init__(self):
        self.entries = []

    @contextmanager
    def decision(self, *, rows, stage, stage_names, frame_index, label, inputs, sim_time_s=None,
                 target_stage=None):
        # stage/request_stage retain the actual FSM request phase for replay;
        # target_stage names the consumer used for task failure attribution.
        entry = {"rows": snapshot(rows), "stage": snapshot(stage),
                 "stage_names": stage_names, "frame_index": int(frame_index),
                 "label": label, "sim_time_s": snapshot(sim_time_s), "inputs": snapshot(inputs), "records": [],
                 "target_stage": snapshot(stage if target_stage is None else target_stage)}
        from gr00t.rl.resource_trace import get_trace, cuda_storage_bytes
        if get_trace() is not None:
            entry['_retained_cuda_bytes'] = cuda_storage_bytes(entry)
        self.entries.append(entry)
        active_token = _ACTIVE.set(entry)
        row_token = _ROWS.set(rows)
        try:
            yield
        finally:
            _ROWS.reset(row_token)
            _ACTIVE.reset(active_token)

    def diagnostics(self, rows, label, values):
        _append("diagnostics", {"label": label, "values": values}, rows)

    def episode(self, env_id):
        """Materialize one completed row, without transferring other rows' banks."""
        cache = getattr(self, '_owner_host_cache', None)
        if cache is None:
            self._owner_host_cache = cache = {}

        def owners(value):
            key = id(value)
            if key not in cache:
                cache[key] = host(value)
            return cache[key]

        def selected(value, offset, count):
            if hasattr(value, 'shape') and len(value.shape) and value.shape[0] == count:
                return host(value[offset])
            if isinstance(value, dict):
                return {key: selected(item, offset, count) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return [selected(item, offset, count) for item in value]
            return host(value)

        output = []
        for entry in self.entries:
            rows = owners(entry['rows'])
            matches = np.flatnonzero(rows == env_id)
            if not len(matches):
                continue
            offset, count = int(matches[0]), len(rows)
            stage = int(host(entry['stage'][offset]))
            target = int(host(entry['target_stage'][offset]))
            sim_time = host(entry['sim_time_s'])
            record = dict(id=f'plan_{len(output):05d}', frame_index=entry['frame_index'],
                sim_time_ns=None if sim_time is None else round(float(sim_time)*1e9),
                stage=entry['stage_names'][stage], request_stage=entry['stage_names'][stage],
                target_stage=entry['stage_names'][target], label=entry['label'],
                inputs=selected(entry['inputs'], offset, count),
                searches=[], trajectories=[], diagnostics=[])
            for kind, owner_tensor, values in entry['records']:
                local_rows = owners(owner_tensor)
                local = np.flatnonzero(local_rows == env_id)
                if len(local):
                    record[kind].append(selected(values, int(local[0]), len(local_rows)))
            for trajectory in record['trajectories']:
                length = max(int(trajectory['length']), 0)
                trajectory['channels'] = {key: value[:length] for key, value in trajectory['channels'].items()}
            output.append(record)
        return output

    def episodes(self, num_envs):
        output = [[] for _ in range(num_envs)]
        for entry in self.entries:
            item = host(entry)
            rows = item["rows"].tolist()
            for offset, row in enumerate(rows):
                record = {"id": f"plan_{len(output[row]):05d}",
                          "frame_index": item["frame_index"],
                          "sim_time_ns": None if item["sim_time_s"] is None else round(float(item["sim_time_s"]) * 1e9),
                          "stage": item["stage_names"][int(item["stage"][offset])],
                          "request_stage": item["stage_names"][int(item["stage"][offset])],
                          "target_stage": item["stage_names"][int(item["target_stage"][offset])],
                          "label": item["label"], "inputs": row_value(item["inputs"], offset, len(rows)),
                          "searches": [], "trajectories": [], "diagnostics": []}
                for kind, owners, values in item["records"]:
                    matches = np.flatnonzero(owners == row)
                    if len(matches):
                        record[kind].append(row_value(values, int(matches[0]), len(owners)))
                for trajectory in record["trajectories"]:
                    length = int(trajectory["length"])
                    trajectory["channels"] = {key: value[:max(length, 0)]
                                              for key, value in trajectory["channels"].items()}
                output[row].append(record)
        return output
