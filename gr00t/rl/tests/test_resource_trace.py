import json
from types import SimpleNamespace as NS

import pytest

from gr00t.rl import resource_trace as rt


def events(trace):
    return [json.loads(line) for line in trace.path.read_text().splitlines()]


def test_nested_phases_errors_and_summary(tmp_path):
    counter = [0]
    def sample():
        counter[0] += 1
        return dict(torch_allocated_bytes=counter[0], torch_peak_allocated_bytes=counter[0])
    trace = rt.ResourceTrace(tmp_path, sample=sample)
    with trace.phase('planning.restore', seeds=[15], target_stages=['STOW']):
        with pytest.raises(ValueError):
            with trace.phase('inner'):
                raise ValueError('expected')
    trace.close()
    trace.close()
    rows = events(trace)
    assert sum(r['event'] == 'trace_end' for r in rows) == 1
    summary = rt.summarize(rows)
    assert next(p for p in summary['phases'] if p['name'] == 'inner')['status'] == 'error'
    outer = next(p for p in summary['phases'] if p['name'] == 'planning.restore')
    assert outer['delta']['torch_allocated_bytes'] > 0
    assert outer['metadata']['seeds'] == [15]
    assert trace.path.with_suffix('.summary.json').is_file()


def test_no_cuda_initialization(tmp_path, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'torch', NS(cuda=NS(is_initialized=lambda: False)))
    trace = rt.ResourceTrace(tmp_path)
    assert trace.resources()['cuda_initialized'] is False
    trace.close()


def test_allocator_fragmentation_counters_without_gpu_content_read(tmp_path, monkeypatch):
    import sys
    queried = []
    cuda = NS(is_initialized=lambda: True, current_device=lambda: 0,
        memory_allocated=lambda d: 100, memory_reserved=lambda d: 1000,
        max_memory_allocated=lambda d: 200, max_memory_reserved=lambda d: 1000,
        memory_stats=lambda d: queried.append(d) or {
            'active_bytes.all.current': 110,
            'inactive_split_bytes.all.current': 700,
            'requested_bytes.all.current': 90,
            'segment.all.current': 12, 'num_alloc_retries': 2, 'num_ooms': 0})
    monkeypatch.setitem(sys.modules, 'torch', NS(cuda=cuda))
    trace = rt.ResourceTrace(tmp_path, sample=lambda: {})
    trace.handle = 'handle'
    trace.nvml = NS(nvmlDeviceGetUUID=lambda h: 'GPU-test',
        nvmlDeviceGetMemoryInfo=lambda h: NS(used=1500, total=2000),
        nvmlDeviceGetComputeRunningProcesses=lambda h: [])
    result = trace.resources()
    assert queried == [0]
    assert result['torch_unused_reserved_bytes'] == 900
    assert result['torch_inactive_split_bytes'] == 700
    assert result['torch_active_bytes'] == 110
    assert result['torch_requested_bytes'] == 90
    assert result['torch_allocator_segments'] == 12
    assert result['torch_allocator_retries'] == 2
    assert result['torch_allocator_ooms'] == 0
    trace.close()


def test_nvml_uuid_and_container_pid_ambiguity(tmp_path, monkeypatch):
    import sys
    memory = NS(used=1000, total=2000)
    processes = [NS(pid=12345678, usedGpuMemory=900)]
    queried = []
    nv = NS(nvmlInit=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda uuid: queried.append(uuid) or 'handle',
        nvmlDeviceGetUUID=lambda h: 'GPU-abc',
        nvmlDeviceGetMemoryInfo=lambda h: memory,
        nvmlDeviceGetComputeRunningProcesses=lambda h: processes)
    cuda = NS(is_initialized=lambda: True, current_device=lambda: 0,
        memory_allocated=lambda d: 100, memory_reserved=lambda d: 300,
        max_memory_allocated=lambda d: 200, max_memory_reserved=lambda d: 400,
        get_device_properties=lambda d: NS(uuid='abc'))
    monkeypatch.setitem(sys.modules, 'torch', NS(cuda=cuda))
    monkeypatch.setitem(sys.modules, 'pynvml', nv)
    trace = rt.ResourceTrace(tmp_path)
    result = trace.resources()
    assert queried == ['GPU-abc']
    assert result['process_gpu_bytes'] == 900
    assert result['torch_unused_reserved_bytes'] == 200
    assert result['process_gpu_minus_torch_reserved_bytes'] == 600
    processes.append(NS(pid=12345679, usedGpuMemory=50))
    assert 'process_gpu_bytes' not in trace.resources()
    trace.close()


def test_background_samples_keep_scope_and_stack(tmp_path):
    trace = rt.ResourceTrace(tmp_path, interval=.01, sample=lambda: {})
    trace.start()
    import time
    with trace.phase('long_planning'):
        time.sleep(.06)
    trace.close()
    samples = [r for r in events(trace) if r['event'] == 'sample']
    assert samples and samples[0]['main_thread_stack']
    assert any(s['active_scopes'][0]['name'] == 'long_planning' for s in samples if s['active_scopes'])


def test_disable_and_reconfigure_closes_previous_session(tmp_path, monkeypatch):
    monkeypatch.setenv('COLLECTION_RESOURCE_TRACE', '1')
    monkeypatch.setattr(rt, '_TRACE', None)
    first = rt.configure(tmp_path/'first')
    second = rt.configure(tmp_path/'second')
    assert first.closed and second is rt.get_trace()
    monkeypatch.setenv('COLLECTION_RESOURCE_TRACE', '0')
    assert rt.configure(tmp_path/'disabled') is None
    assert second.closed and not (tmp_path/'disabled').exists()


def test_unique_cuda_storages_counted_once():
    class Tensor:
        is_cuda = True
        device = 'cuda:0'
        def untyped_storage(self):
            return NS(data_ptr=lambda: 42, nbytes=lambda: 128)
    assert rt.cuda_storage_bytes({'a': Tensor(), 'views': [Tensor(), Tensor()]}) == 128


def test_retained_planning_records_and_live_summary(tmp_path):
    trace = rt.ResourceTrace(tmp_path, sample=lambda: {})
    trace.emit('planning_retained_tensors', method='plan_restore', frame_index=10,
        seeds=[48], target_stages=['STOW'], planning_journal_cuda_storage_bytes=123,
        planning_journal_entries=1)
    summary = rt.summarize(events(trace))
    assert summary['retained_planning_tensors'][0]['planning_journal_cuda_storage_bytes'] == 123
    trace.close()


def test_shared_planner_records_consumer_and_seed(tmp_path, monkeypatch):
    import torch
    from gr00t.rl.tests.test_failure_stage_attribution import FSM, DoorStage
    from gr00t.rl.auto_open.tensor_planning import TensorPlanningCoordinator
    trace = rt.ResourceTrace(tmp_path, sample=lambda: {})
    trace.context['seeds'] = [48]
    monkeypatch.setattr(rt, '_TRACE', trace)
    fsm = FSM(DoorStage, [8])
    planner = TensorPlanningCoordinator.__new__(TensorPlanningCoordinator)
    planner.plan_restore = lambda *args: 'planned'
    assert planner.execute_plan('plan_restore', fsm, {}, torch.tensor([0])) == 'planned'
    trace.close()
    summary = rt.summarize(events(trace))
    assert summary['phases'][0]['metadata']['target_stages'] == ['STOW_ARM_AND_CLOSE_GRIPPER']
    assert summary['phases'][0]['metadata']['request_stages'] == ['RESET_HANDLE']
    assert summary['retained_planning_tensors'][0]['seeds'] == [48]


def test_boundaries_counters_and_retained_storage_on_real_cuda(tmp_path, monkeypatch):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('CUDA counter validation')
    from gr00t.rl.data_collection.planning import PlanningJournal
    trace = rt.ResourceTrace(tmp_path, device='cuda:0')
    monkeypatch.setattr(rt, '_TRACE', trace)
    journal = PlanningJournal()
    with trace.phase('controlled_allocation'):
        value = torch.empty(2*1024*1024, device='cuda', dtype=torch.float32)
        with journal.decision(rows=torch.tensor([0], device='cuda'), stage=torch.tensor([1], device='cuda'),
                stage_names={1:'TEST'}, frame_index=0, label='test', inputs={'value':value}):
            pass
    trace.close()
    summary = rt.summarize(events(trace))
    assert journal.entries[0]['_retained_cuda_bytes'] >= 8*1024*1024
    end = summary['phases'][0]
    assert end['after']['torch_allocated_bytes'] >= 16*1024*1024
    assert 'gpu_uuid' in end['after']
    assert 'device_used_bytes' in end['after']
    assert 'resource_query_error' not in end['after']
