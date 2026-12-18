"""Startup instrumentation stays observable on stalls and inert when disabled."""
import json
import threading

import pytest
from gr00t.rl import startup_timing as module


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setenv(module.SWITCH,'0')
    monkeypatch.setattr(module,'_timing',None)
    yield
    if module._timing is not None:module._timing.finish('test_end')


def test_off_keeps_function_identity_and_creates_no_diagnostic_files_or_thread(tmp_path,monkeypatch):
    monkeypatch.setenv('AUTO_OPEN_STARTUP_TIMING_FILE',str(tmp_path/'absent/trace.jsonl'))
    def function():return 7
    assert module.startup_phase('off')(function) is function
    before={t.ident for t in threading.enumerate()}
    assert module.timed_call('off',function)==7
    module.get_startup_timing().configure(tmp_path/'absent/trace.jsonl')
    assert module._timing is None and not list(tmp_path.iterdir())
    assert {t.ident for t in threading.enumerate()}==before


def test_nested_spans_are_flushed_before_work_finishes_and_keep_parent_links(tmp_path):
    path=tmp_path/'trace.jsonl';timing=module.StartupTiming(path,interval_s=3600)
    outer=timing.begin('outer');inner=timing.begin('inner',env_id=3,seed=38)
    events=read(path)
    assert events[-1]['event']=='phase_begin' and events[-1]['name']=='inner'
    timing.end(inner);timing.end(outer);timing.finish()
    summary=json.loads(path.with_suffix('.summary.json').read_text())
    by_name={e['name']:e for e in summary['phases']}
    assert by_name['inner']['parent_id']==by_name['outer']['span_id']
    assert by_name['outer']['duration_s']>=by_name['inner']['duration_s']>=0
    assert not summary['unfinished'] and summary['inclusive_durations']
    assert not timing.thread.is_alive()


def test_exception_and_unfinished_phase_are_visible_after_aborted_startup(tmp_path):
    path=tmp_path/'trace.jsonl';timing=module.StartupTiming(path)
    timing.begin('native_call_never_returned')
    with pytest.raises(ValueError):
        with timing.phase('failure'):raise ValueError('do not log request payload')
    timing.finish('error')
    summary=module.summarize(read(path))
    assert summary['unfinished'][0]['name']=='native_call_never_returned'
    assert summary['phases'][0]['exception_type']=='ValueError'
    assert 'request payload' not in path.read_text()


def test_heartbeat_records_active_phase_and_resources_while_main_work_waits(tmp_path):
    path=tmp_path/'trace.jsonl';timing=module.StartupTiming(path,interval_s=.01)
    signal=threading.Event();original=timing.mark
    def mark(event,**fields):
        original(event,**fields)
        if event=='heartbeat':signal.set()
    timing.mark=mark
    token=timing.begin('slow_scene_load')
    assert signal.wait(2.)
    timing.end(token);timing.finish()
    heartbeat=next(e for e in read(path) if e['event']=='heartbeat')
    assert heartbeat['active_phases'][0]['name']=='slow_scene_load'
    assert heartbeat['main_thread_stack'] and 'process' in heartbeat


def test_threads_have_independent_parent_stacks(tmp_path):
    timing=module.StartupTiming(tmp_path/'trace.jsonl')
    parent=timing.begin('main')
    def work():
        with timing.phase('sidecar'):pass
    worker=threading.Thread(target=work);worker.start();worker.join()
    timing.end(parent);timing.finish()
    sidecar=next(e for e in timing.events if e['event']=='phase_begin' and e['name']=='sidecar')
    assert sidecar['parent_id'] is None


def test_pending_import_events_flush_when_output_becomes_known(tmp_path):
    timing=module.StartupTiming();token=timing.begin('imports');timing.end(token)
    path=tmp_path/'trace.jsonl';timing.configure(path);timing.finish()
    assert any(e.get('name')=='imports' for e in read(path))


@pytest.mark.parametrize('model_first',[False,True])
def test_online_window_includes_first_response_even_when_model_starts_after_step40(tmp_path,model_first):
    timing=module.StartupTiming(tmp_path/'trace.jsonl')
    if model_first:timing.first_model_chunk(1)
    timing.decisions_complete(need_model=True)
    if not model_first:
        assert timing.active
        timing.first_model_chunk(150)
    assert not timing.active
    assert any(e['event']=='first_model_chunk' for e in timing.events)


def test_rank_wave_pid_identity_and_post_finish_calls(tmp_path,monkeypatch):
    monkeypatch.setenv(module.SWITCH,'1')
    monkeypatch.setenv('AUTO_OPEN_RANK','1');monkeypatch.setenv('CUDA_VISIBLE_DEVICES','3')
    monkeypatch.setenv('AUTO_OPEN_RANK_WAVE','2')
    monkeypatch.setenv('AUTO_OPEN_STARTUP_TIMING_FILE',str(tmp_path/'rank1.wave2.startup.pid{pid}.jsonl'))
    @module.startup_phase('startup')
    def function():return 17
    assert function()==17
    timing=module.get_startup_timing();timing.decisions_complete()
    before=timing.path.read_text()
    assert function()==17 and timing.path.read_text()==before
    event=read(timing.path)[0]
    assert event['rank']=='1' and event['gpu']=='3' and event['wave']=='2'
    assert '{pid}' not in timing.path.name


def test_summary_cli_recovers_partial_crash_log(tmp_path):
    import subprocess,sys
    timing=module.StartupTiming(tmp_path/'crash.jsonl')
    timing.begin('unfinished_native_call');timing.finish('error')
    with timing.path.open('a') as stream:stream.write('{"event":')
    result=subprocess.run([sys.executable,'-m','gr00t.rl.startup_timing',str(timing.path)],
                          check=True,capture_output=True,text=True)
    summary=json.loads(result.stdout)
    assert summary['unfinished'][0]['name']=='unfinished_native_call'
    assert summary['terminal']['status']=='error'


def test_diagnostic_disk_failure_does_not_prevent_task_work(tmp_path,capsys):
    blocker=tmp_path/'not_a_directory';blocker.write_text('x')
    timing=module.StartupTiming(blocker/'trace.jsonl')
    assert not timing.active
    with timing.phase('work'):
        result=17
    assert result==17 and 'diagnostic write failed' in capsys.readouterr().err


def test_summary_separates_repeated_operations_and_subtracts_only_child_union():
    def start(ident,name,t,parent=None,thread=1,**fields):
        return dict(event='phase_begin',span_id=ident,name=name,elapsed_s=t,
                    parent_id=parent,thread_id=thread,resources={'read_bytes':int(t*10)},**fields)
    def end(ident,name,t,duration):
        return dict(event='phase_end',span_id=ident,name=name,elapsed_s=t,
                    duration_s=duration,status='ok',resources={'read_bytes':int(t*10)})
    events=[start(1,'boot',0),start(2,'read',1,1,operation='disk'),end(2,'read',4,3),
            start(3,'read',3,1,operation='disk'),end(3,'read',5,2),
            start(4,'background',0,thread=2),end(4,'background',10,10),
            start(5,'read',6,1,operation='network'),end(5,'read',8,2),end(1,'boot',10,10)]
    summary=module.summarize(events)
    boot=next(p for p in summary['phases'] if p['name']=='boot')
    assert boot['self_wall_s']==4  # child union [1,5] + [6,8], background overlaps
    assert boot['resource_delta']['read_bytes']==100
    disk=next(p for p in summary['aggregates'] if p['operation']=='disk')
    assert disk['count']==2 and disk['total_inclusive_s']==5
    assert disk['p95_s']==3 and disk['p50_s']==2
    assert next(p for p in summary['phases'] if p['span_id']==2)['metadata']['operation']=='disk'


def test_boot_sdk_timers_restore_owned_and_inherited_methods_on_exception(tmp_path,monkeypatch):
    monkeypatch.setenv(module.SWITCH,'1')
    timing=module.StartupTiming(tmp_path/'trace.jsonl')
    monkeypatch.setattr(module,'_timing',timing)
    class Base:
        def inherited(self):return 7
    class SDK(Base):
        def boot(self):return self.inherited()
    original=SDK.boot
    with pytest.raises(ValueError):
        with module.startup_methods(((SDK,('boot','inherited','absent'),'sdk'),)):
            assert SDK.boot is not original
            assert SDK().boot()==7
            raise ValueError('task error')
    assert SDK.boot is original and 'inherited' not in vars(SDK)
    timing.finish()
    phases=[e for e in timing.events if e['event']=='phase_end']
    assert {p['name'] for p in phases}=={'sdk.boot','sdk.inherited'}
    assert all('resources' in p for p in phases)
    assert any(e['event']=='sdk_timing_method_missing' for e in timing.events)


def test_disabled_sdk_instrumentation_does_not_touch_methods():
    class SDK:
        def boot(self):return 7
    original=SDK.boot
    with module.startup_methods(((SDK,('boot',),'sdk'),)):
        assert SDK.boot is original and SDK().boot()==7
    assert module._timing is None


def test_network_diagnostics_split_actual_tcp_wait_and_never_log_payload(tmp_path,monkeypatch):
    import socket,struct
    from gr00t.rl.data_collection.dagger_transport import WholebodyJSONClient,receive_exact
    monkeypatch.setenv(module.SWITCH,'1')
    timing=module.StartupTiming(tmp_path/'trace.jsonl')
    monkeypatch.setattr(module,'_timing',timing)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0));listener.listen();listener.settimeout(3)
        address=listener.getsockname()
        def serve():
            stream,_=listener.accept()
            with stream:
                count=struct.unpack('!Q',receive_exact(stream,8))[0]
                request=json.loads(receive_exact(stream,count))
                response=json.dumps(dict(version=2,session=request['session'],ok=True)).encode()
                stream.sendall(struct.pack('!Q',len(response))+response)
        worker=threading.Thread(target=serve);worker.start()
        client=WholebodyJSONClient('tcp://%s:%s'%address)
        assert client._exchange(address,dict(version=2,session=client.session,op='observe',private_payload='secret_image_data'))['ok']
        client.closed=True
        worker.join(3);assert not worker.is_alive()
    timing.finish()
    phases={e['name'] for e in timing.events if e['event']=='phase_end'}
    assert {'model.serialize_request','model.channel_lock_wait','model.tcp_connect','model.send_request',
            'model.wait_response_header','model.receive_response_body','model.decode_response'}<=phases
    assert 'secret_image_data' not in timing.path.read_text()
