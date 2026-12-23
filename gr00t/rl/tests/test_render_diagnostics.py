"""Native capture is scoped, restored, and completely absent with diagnostics off."""
import json
import sys
from types import SimpleNamespace as NS, ModuleType
import pytest

from gr00t.rl import startup_timing, render_diagnostics as module


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setenv(startup_timing.SWITCH, '1')
    monkeypatch.setenv('AUTO_OPEN_RENDER_DIAGNOSTICS', '1')
    timing = startup_timing.StartupTiming(tmp_path/'startup.jsonl', interval_s=3600)
    monkeypatch.setattr(module, 'get_startup_timing', lambda: timing)
    monkeypatch.setattr(startup_timing, 'get_startup_timing', lambda: timing)
    settings_dict = {'/plugins/carb.profiler-cpu.plugin/filePath': 'external.gz',
                     '/plugins/carb.profiler-cpu.plugin/saveProfile': False}
    calls = []
    def set_value(key, value):
        settings_dict[key] = value
        calls.append(('setting', key, value))
    settings = NS(get=settings_dict.get, set=set_value, destroy_item=lambda key:settings_dict.pop(key, None))
    profiler = NS(mask=8)
    profiler.begin = lambda *args:calls.append(('native_zone_begin',args))
    profiler.end = lambda *args:calls.append(('native_zone_end',args))
    profiler.get_capture_mask = lambda:profiler.mask
    profiler.set_capture_mask = lambda mask:setattr(profiler, 'mask', mask)
    carb = ModuleType('carb');carb.__file__='/kit/kernel/py/carb/__init__.py'
    carb.profiler = ModuleType('carb.profiler');carb.settings = ModuleType('carb.settings')
    carb.profiler.acquire_profiler_interface = lambda **kw:profiler
    carb.profiler.is_profiler_active = lambda:True
    carb.settings.get_settings = lambda:settings
    carb.get_framework = lambda:NS(load_plugins=lambda **kw:calls.append(('load',kw)))
    for name,value in [('carb',carb),('carb.profiler',carb.profiler),('carb.settings',carb.settings)]:
        monkeypatch.setitem(sys.modules,name,value)
    class Sim:
        def forward(self):calls.append(('forward',))
        def set_setting(self,key,value):calls.append(('set_setting',key,value))
        def set_render_mode(self,mode):calls.append(('mode',mode))
    app = NS(update=lambda:calls.append(('app_update',)))
    sim = Sim();sim._app=app
    yield NS(timing=timing,settings=settings_dict,profiler=profiler,
             sim=sim,app=app,calls=calls,path=tmp_path)
    timing.finish('test')


def test_native_cpu_and_sdk_details_are_saved_and_settings_restored(runtime, monkeypatch):
    monkeypatch.setenv('AUTO_OPEN_RENDER_DIAGNOSTIC_CAPTURES','2')
    r=runtime;previous=r.settings.copy()
    with module.render_diagnostics(r.sim):
        assert r.profiler.mask==9
        r.sim.forward();r.sim.set_setting('/app/player/playSimulations',False)
        r.sim._app.update()
    assert r.sim._app is r.app and 'forward' not in vars(r.sim)
    assert r.settings==previous and r.profiler.mask==8
    records=[json.loads(line) for path in r.path.glob('*.native.jsonl') for line in path.read_text().splitlines()]
    assert any(row['event']=='native_cpu_enabled' for row in records)
    assert any(call[0]=='setting' and call[1].endswith('saveProfile') and call[2] for call in r.calls)
    assert any(row['event']=='native_threads' for row in records)
    assert any(row['event']=='native_cpu_file_status' for row in records)
    names=[row['name'] for row in r.timing.events if row['event']=='phase_end']
    assert 'render.kit_app_update' in names and 'render.forward' in names
    # Each scope gets a distinct native file; no overwrite at a later retry.
    with module.render_diagnostics(r.sim):r.sim._app.update()
    assert len(list(r.path.glob('*.native.jsonl')))==2


def test_original_exception_and_app_survive_capture_failure(runtime):
    r=runtime
    with pytest.raises(ValueError,match='original'):
        with module.render_diagnostics(r.sim):raise ValueError('original')
    assert r.sim._app is r.app and 'set_setting' not in vars(r.sim)
    assert r.profiler.mask==8


def test_external_native_file_capture_is_not_reconfigured(runtime):
    r=runtime;r.settings['/plugins/carb.profiler-cpu.plugin/saveProfile']=True
    with module.render_diagnostics(r.sim):r.sim._app.update()
    assert not any(call[0]=='setting' for call in r.calls)
    assert r.settings['/plugins/carb.profiler-cpu.plugin/saveProfile']


def test_switch_off_does_not_import_native_modules_or_modify_sim(runtime,monkeypatch):
    r=runtime;monkeypatch.setenv('AUTO_OPEN_RENDER_DIAGNOSTICS','0')
    with module.render_diagnostics(r.sim):assert r.sim._app is r.app
    assert not r.calls and not list(r.path.glob('*.native.jsonl'))


def test_missing_native_backend_does_not_disable_sdk_timing(runtime,monkeypatch):
    r=runtime
    import carb.profiler
    def missing(**kwargs):raise RuntimeError('backend unavailable')
    monkeypatch.setattr(carb.profiler,'acquire_profiler_interface',missing)
    with module.render_diagnostics(r.sim):r.sim._app.update()
    assert ('app_update',) in r.calls and r.sim._app is r.app
    records=[json.loads(line) for path in r.path.glob('*.native.jsonl') for line in path.read_text().splitlines()]
    assert any(row['event']=='native_cpu_unavailable' for row in records)


def test_launcher_adds_cpu_to_native_dispatch_and_respects_diagnostic_switch(monkeypatch):
    from legged_gym.utils.isaaclab_app import _configure_render_diagnostic_backend
    monkeypatch.setenv(startup_timing.SWITCH,'0')
    args=NS(kit_args='--/other/value=3')
    _configure_render_diagnostic_backend(args)
    assert args.kit_args=='--/other/value=3'
    monkeypatch.setenv(startup_timing.SWITCH,'1')
    monkeypatch.setenv('AUTO_OPEN_RENDER_DIAGNOSTICS','0')
    _configure_render_diagnostic_backend(args)
    assert args.kit_args=='--/other/value=3'
    monkeypatch.setenv('AUTO_OPEN_RENDER_DIAGNOSTICS','1')
    monkeypatch.setattr(startup_timing,'_timing',startup_timing._disabled)
    _configure_render_diagnostic_backend(args)
    assert '--/app/profilerBackend=[cpu,nvtx]' in args.kit_args
    assert '--/profiler/gpu=true' in args.kit_args
    _configure_render_diagnostic_backend(args)
    assert args.kit_args.count('--/app/profilerBackend=')==1
    args.kit_args='--/app/profilerBackend=tracy'
    _configure_render_diagnostic_backend(args)
    assert '--/app/profilerBackend=[cpu,tracy]' in args.kit_args


def test_default_budget_captures_once_even_without_startup_milestones(runtime):
    r=runtime
    for _ in range(100):
        with module.render_diagnostics(r.sim):
            r.sim._app.update()
    assert r.timing.active  # Simulate the missing replay decision milestone.
    assert len(list(r.path.glob('*.native.jsonl'))) == 1
    assert sum(call[0]=='load' for call in r.calls) == 1
    assert sum(call[0]=='app_update' for call in r.calls) == 100
    assert r.sim._app is r.app
    assert sum(event.get('event')=='render_diagnostic_capture_limit' for event in r.timing.events) == 1


def test_zero_budget_never_touches_native_profiler(runtime, monkeypatch):
    monkeypatch.setenv('AUTO_OPEN_RENDER_DIAGNOSTIC_CAPTURES','0')
    with module.render_diagnostics(runtime.sim):
        assert runtime.sim._app is runtime.app
    assert not runtime.calls
    assert not list(runtime.path.glob('*.native.jsonl'))
