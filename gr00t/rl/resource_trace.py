"""Shared passive resource timeline: startup, planning and control, every task.

No CUDA fences, peak resets, cache clearing, or GPU tensor content reads.
Boundary counters attribute new allocator lifetime peaks; NVML sampling may miss
short native peaks and must not be confused with function-owned allocations.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time
import uuid

from gr00t.rl.diagnostic_stacks import thread_stack_locations

_TRACE = None


def enabled():
    return os.environ.get('COLLECTION_RESOURCE_TRACE', '1') != '0'


def cuda_storage_bytes(value, seen=None):
    """Count actual unique retained CUDA storages, including shared views once."""
    seen = set() if seen is None else seen
    if hasattr(value, 'is_cuda') and value.is_cuda:
        storage = value.untyped_storage()
        key = (str(value.device), storage.data_ptr())
        if key in seen:
            return 0
        seen.add(key)
        return storage.nbytes()
    if isinstance(value, dict):
        return sum(cuda_storage_bytes(v, seen) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(cuda_storage_bytes(v, seen) for v in value)
    return 0


class ResourceTrace:
    def __init__(self, root, *, interval=1., sample=None, device=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / f'resources.pid{os.getpid()}.{uuid.uuid4().hex[:8]}.jsonl'
        self.interval = interval
        self.sample = sample or self.resources
        self.started = time.monotonic()
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.scopes = {}
        self.context = {}
        self.counter = 0
        self.nvml = self.handle = None
        self.device = int(str(device).split(":")[1]) if str(device).startswith("cuda:") else None
        self.warning = None
        self.thread = None
        self.closed = False
        self.emit('trace_begin', semantics='passive counters; host wall time; sampled native memory; no exclusive GPU kernel timing')

    def resources(self):
        result = {'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
        torch = sys.modules.get('torch')
        if torch is None or not torch.cuda.is_initialized():
            result['cuda_initialized'] = False
            return result
        try:
            if self.device is None:
                self.device = torch.cuda.current_device()
            dev = self.device
            result.update(cuda_initialized=True, cuda_device=dev,
                torch_allocated_bytes=torch.cuda.memory_allocated(dev),
                torch_reserved_bytes=torch.cuda.memory_reserved(dev),
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(dev),
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(dev))
            result['torch_unused_reserved_bytes'] = result['torch_reserved_bytes']-result['torch_allocated_bytes']
            # Allocator counters only: no tensor transfer, CUDA fence or
            # allocation history capture. Separate idle segments from split
            # blocks when a planning workspace expands the reserved pool.
            memory_stats = getattr(torch.cuda, 'memory_stats', None)
            if memory_stats is not None:
                stats = memory_stats(dev)
                for native, field in (
                    ('active_bytes.all.current', 'torch_active_bytes'),
                    ('inactive_split_bytes.all.current', 'torch_inactive_split_bytes'),
                    ('requested_bytes.all.current', 'torch_requested_bytes'),
                    ('segment.all.current', 'torch_allocator_segments'),
                    ('num_alloc_retries', 'torch_allocator_retries'),
                    ('num_ooms', 'torch_allocator_ooms'),
                ):
                    if native in stats:
                        result[field] = stats[native]
            if self.handle is None:
                import pynvml
                pynvml.nvmlInit()
                props = torch.cuda.get_device_properties(dev)
                self.nvml = pynvml
                gpu_uuid = str(props.uuid)
                if not gpu_uuid.startswith(('GPU-', 'MIG-')):
                    gpu_uuid = 'GPU-'+gpu_uuid
                self.handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
            nv, handle = self.nvml, self.handle
            result['gpu_uuid'] = nv.nvmlDeviceGetUUID(handle)
            memory = nv.nvmlDeviceGetMemoryInfo(handle)
            result.update(device_used_bytes=memory.used, device_total_bytes=memory.total)
            processes = nv.nvmlDeviceGetComputeRunningProcesses(handle)
            result['compute_processes'] = [dict(pid=p.pid, used_bytes=p.usedGpuMemory) for p in processes]
            # NVML PIDs are in the host namespace. Never silently equate a
            # container-local PID to a host PID. Sole-compute-process inference
            # is explicitly labeled and disabled when multiple processes exist.
            host_pid = None
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('NSpid:'):
                    pids = line.split()[1:]
                    if len(pids) > 1:
                        host_pid = int(pids[0])
            matched = [p for p in processes if p.pid == host_pid] if host_pid else []
            if matched or len(processes) == 1:
                owner = matched[0] if matched else processes[0]
                result.update(process_gpu_bytes=owner.usedGpuMemory, nvml_process_pid=owner.pid,
                    process_attribution='host_namespace_pid' if matched else 'sole_compute_process_on_device')
                if 0 <= owner.usedGpuMemory <= memory.total:
                    result['process_gpu_minus_torch_reserved_bytes'] = owner.usedGpuMemory-result['torch_reserved_bytes']
        except Exception as exc:
            result['resource_query_error'] = f'{type(exc).__name__}: {exc}'
        return result

    def emit(self, event, **fields):
        with self.lock:
            row = dict(event=event, unix_s=time.time(), elapsed_s=time.monotonic()-self.started,
                       pid=os.getpid(), rank=os.environ.get('AUTO_OPEN_RANK'),
                       context=dict(self.context), active_scopes=list(self.scopes.values()),
                       resources=self.sample(), **fields)
            try:
                with self.path.open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
            except OSError as exc:
                self.stop.set()
                self.warning = str(exc)
                print(f'[resource-trace] write failed: {exc}', file=sys.stderr, flush=True)
            return row

    def start(self):
        if self.thread is not None:
            return
        def poll():
            while not self.stop.wait(self.interval):
                fields = {}
                ident = threading.main_thread().ident
                stack = thread_stack_locations(thread_ids={ident}).get(ident)
                if stack is not None:
                    fields['main_thread_stack'] = stack
                self.emit('sample', **fields)
        self.thread = threading.Thread(target=poll, name='collection-resource-trace', daemon=True)
        self.thread.start()

    @contextmanager
    def phase(self, name, **metadata):
        with self.lock:
            self.counter += 1
            token = self.counter
            self.scopes[token] = dict(id=token, name=name, thread_id=threading.get_ident(), metadata=metadata)
        before = self.emit('phase_begin', span_id=token, name=name, metadata=metadata)
        started = time.perf_counter()
        status = 'ok'
        try:
            yield
        except BaseException:
            status = 'error'
            raise
        finally:
            self.emit('phase_end', span_id=token, name=name, status=status,
                      host_wall_s=time.perf_counter()-started, metadata=metadata,
                      before_resources=before['resources'])
            with self.lock:
                self.scopes.pop(token, None)

    def close(self, status='finished'):
        if self.closed:
            return
        self.closed = True
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        self.emit('trace_end', status=status)
        try:
            events = [json.loads(line) for line in self.path.read_text().splitlines()]
            self.path.with_suffix('.summary.json').write_text(json.dumps(summarize(events), indent=2)+'\n')
        except (OSError, ValueError) as exc:
            print(f'[resource-trace] summary failed: {exc}', file=sys.stderr, flush=True)


def configure(root, *, device=None):
    global _TRACE
    if _TRACE is not None:
        _TRACE.close('next_batch')
        _TRACE = None
    if enabled():
        _TRACE = ResourceTrace(root, device=device)
        _TRACE.start()
    return _TRACE


def get_trace():
    return _TRACE if _TRACE is not None and not _TRACE.closed else None


@contextmanager
def resource_phase(name, **metadata):
    trace = get_trace()
    if trace is None:
        yield
    else:
        with trace.phase(name, **metadata):
            yield


def report_boundary(event, **fields):
    trace = get_trace()
    if trace is not None:
        trace.emit(event, **fields)



def finish(status='finished'):
    trace = get_trace()
    if trace is not None:
        trace.close(status)


def traced_call(name):
    from functools import wraps
    def decorate(function):
        @wraps(function)
        def call(*args, **kwargs):
            with resource_phase(name):
                return function(*args, **kwargs)
        return call
    return decorate


def summarize(events):
    phases, retained = [], []
    for event in events:
        if event['event'] == 'phase_end':
            before, after = event['before_resources'], event['resources']
            counters = ('torch_allocated_bytes', 'torch_reserved_bytes',
                        'torch_peak_allocated_bytes', 'torch_peak_reserved_bytes',
                        'process_gpu_bytes', 'device_used_bytes')
            phases.append(dict(name=event['name'], status=event['status'],
                host_wall_s=event['host_wall_s'], metadata=event.get('metadata', {}),
                before=before, after=after,
                delta={k: after[k]-before[k] for k in counters if k in before and k in after}))
        if event['event'] == 'planning_retained_tensors':
            retained.append({k: event[k] for k in ('method', 'frame_index', 'seeds',
                'target_stages', 'planning_journal_cuda_storage_bytes', 'planning_journal_entries')})
    peaks = {}
    for key in ('torch_allocated_bytes', 'torch_reserved_bytes', 'torch_peak_allocated_bytes',
                'torch_peak_reserved_bytes', 'process_gpu_bytes', 'device_used_bytes'):
        samples = [e for e in events if key in e['resources']]
        if samples:
            first = max(samples, key=lambda e: e['resources'][key])
            peaks[key] = dict(bytes=first['resources'][key], unix_s=first['unix_s'],
                event=first['event'], active_scopes=first['active_scopes'], context=first['context'],
                main_thread_stack=first.get('main_thread_stack'), name=first.get('name'),
                startup_span=first.get('startup_span'))
    return dict(semantics='host inclusive timings; lifetime allocator peaks are not per-call peaks; NVML peaks are sampled; nested phases must not be summed',
        peaks=peaks, phases=sorted(phases, key=lambda e: e['host_wall_s'], reverse=True),
        retained_planning_tensors=retained,
        startup_boundaries=[e for e in events if e['event'].startswith('startup_phase_')],
        query_errors=sorted(set(e['resources']['resource_query_error'] for e in events
                                if 'resource_query_error' in e['resources'])))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Summarize a live or completed shared resource trace')
    parser.add_argument('trace', type=Path)
    args = parser.parse_args()
    # A writer may be appending the final line. Only complete JSONL records count.
    lines = args.trace.read_text().splitlines(keepends=True)
    events = [json.loads(line) for line in lines if line.endswith('\n')]
    print(json.dumps(summarize(events), indent=2))
