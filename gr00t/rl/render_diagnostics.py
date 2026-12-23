"""Scoped startup render diagnostics; optional native APIs are imported lazily."""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import json
import os
import threading
import time

from gr00t.rl.startup_timing import get_startup_timing, enabled


def thread_sample():
    """Native Linux TIDs (not Python thread IDs), with raw schedstat units."""
    result = []
    for path in Path('/proc/self/task').iterdir():
        try:
            stat = (path/'stat').read_text()
            fields = stat[stat.rindex(')')+2:].split()
            result.append(dict(tid=int(path.name), name=stat[stat.index('(')+1:stat.rindex(')')],
                state=fields[0], user_ticks=int(fields[11]), system_ticks=int(fields[12]),
                wait_channel=(path/'wchan').read_text().strip(),
                schedstat=(path/'schedstat').read_text().strip()))
        except (OSError, ValueError, IndexError):
            continue  # A native worker can exit between directory listing and read.
    return dict(unix_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
                clock_ticks_per_second=os.sysconf('SC_CLK_TCK'), threads=result)


class _AppProxy:
    def __init__(self, app, timing, snapshot):
        self._app, self._timing, self._snapshot = app, timing, snapshot

    def __getattr__(self, name):
        return getattr(self._app, name)

    def update(self, *args, **kwargs):
        self._snapshot('before_update')
        try:
            with self._timing.phase('render.kit_app_update'):
                return self._app.update(*args, **kwargs)
        finally:
            self._snapshot('after_update')


@contextmanager
def render_diagnostics(sim):
    """Instrument the original render path without copying its implementation.

    No extra render, CUDA fence, GPU kernel launch or physics step is introduced.
    Native profiling changes measurement overhead and is explicitly recorded.
    """
    timing = get_startup_timing()
    if not timing.active or os.environ.get('AUTO_OPEN_RENDER_DIAGNOSTICS', '1') != '1':
        yield
        return
    # A replay has no expert/model decision milestones. Independently bound
    # heavyweight native captures even if its startup window stays open.
    limit = int(os.environ.get('AUTO_OPEN_RENDER_DIAGNOSTIC_CAPTURES', '1'))
    if limit < 0:
        raise ValueError('AUTO_OPEN_RENDER_DIAGNOSTIC_CAPTURES must be nonnegative')
    used = getattr(timing, '_native_render_captures', 0)
    if used >= limit:
        if not getattr(timing, '_native_render_limit_reported', False):
            timing._native_render_limit_reported = True
            timing.mark('render_diagnostic_capture_limit', limit=limit)
        yield
        return
    timing._native_render_captures = used + 1
    if timing.path is None:
        timing.mark('render_diagnostics_unavailable', reason='startup trace path is not configured')
        yield
        return
    # The startup counter plus monotonic timestamp avoids cross-process/window collisions.
    prefix = timing.path.with_name(timing.path.stem+'.render-'+str(time.monotonic_ns()))
    output = Path(str(prefix)+'.native.jsonl')
    try:
        stream = output.open('a')
    except OSError as exc:
        timing.mark('render_diagnostics_unavailable', reason=repr(exc))
        yield
        return
    lock = threading.Lock()
    def write(event, **fields):
        try:
            with lock:
                record = dict(event=event, unix_ns=time.time_ns(), monotonic_ns=time.monotonic_ns())
                record.update(fields)
                stream.write(json.dumps(record, default=str)+'\n')
                stream.flush()
        except (OSError, ValueError):
            pass
    timing.mark('render_diagnostics_begin', path=str(output), native_cpu_trace=str(prefix)+'.cpu.json.gz')
    write('coverage', note='Native profiler scopes can be nested; durations must not be summed blindly.',
          native_cpu_units='Native compressed Chrome trace preserves its timestamp/duration units',
          gpu_note='GPU results may be delayed or empty; they do not prove this update ran no GPU work.')
    profiler = settings = gpu = None
    extension_manager = None
    stats_extension_enabled_here = False
    previous_mask = None
    previous_settings = {}
    profile_path = str(prefix)+'.cpu.json.gz'
    setup_token = timing.begin('render.native_profile_setup')
    try:
        try:
            import carb.profiler
            import carb.settings
            settings = carb.settings.get_settings()
            import carb
            carb.get_framework().load_plugins(
                loaded_file_wildcards=['carb.profiler-cpu.plugin'],
                search_paths=[str(Path(carb.__file__).resolve().parents[2]/'plugins')])
            profiler = carb.profiler.acquire_profiler_interface(plugin_name='carb.profiler-cpu.plugin')
            previous_mask = profiler.get_capture_mask()
            keys = ('/plugins/carb.profiler-cpu.plugin/filePath',
                    '/plugins/carb.profiler-cpu.plugin/saveProfile',
                    '/plugins/carb.profiler-cpu.plugin/compressProfile',
                    '/plugins/carb.profiler-cpu.plugin/recordSourceInfo')
            previous_settings = {key: settings.get(key) for key in keys}
            # Do not steal an existing external capture's file or stop it later.
            if previous_settings[keys[1]]:
                write('native_cpu_file_skipped', reason='another native CPU file capture is active')
                previous_settings = {}
            else:
                settings.set(keys[0], profile_path)
                settings.set(keys[2], True)
                settings.set(keys[3], True)
                settings.set(keys[1], True)
            profiler.set_capture_mask(previous_mask | 1)
            write('native_cpu_enabled', previous_mask=previous_mask, file=profile_path,
                  active=carb.profiler.is_profiler_active(), backend=settings.get('/app/profilerBackend'))
        except Exception as exc:
            write('native_cpu_unavailable', error=repr(exc))
        try:
            try:
                from omni.hydra.engine.stats import HydraEngineStats
            except ImportError:
                import omni.kit.app
                extension_manager = omni.kit.app.get_app().get_extension_manager()
                if not extension_manager.is_extension_enabled('omni.hydra.engine.stats'):
                    stats_extension_enabled_here = True
                    extension_manager.set_extension_enabled_immediate('omni.hydra.engine.stats', True)
                from omni.hydra.engine.stats import HydraEngineStats
            gpu = HydraEngineStats('', '')
        except Exception as exc:
            write('native_gpu_unavailable', error=repr(exc))

        timing.end(setup_token)
        setup_token = None

        update_counter = 0
        zone_open = False
        def snapshot(label):
            nonlocal update_counter, zone_open
            if label == 'before_update':
                update_counter += 1
                if profiler is not None:
                    try:
                        profiler.begin(1, 'auto_open.app_update.'+str(update_counter))
                        zone_open = True
                    except Exception as exc:
                        write('native_zone_error', error=repr(exc))
                write('native_update_boundary', label=label, update_index=update_counter)
                return
            if zone_open:
                try:
                    profiler.end(1)
                except Exception as exc:
                    write('native_zone_error', error=repr(exc))
                zone_open = False
            write('native_update_boundary', label=label, update_index=update_counter)
            if gpu is not None:
                try:
                    write('native_gpu_snapshot', label=label, devices=gpu.get_gpu_profiler_result())
                except Exception as exc:
                    write('native_gpu_snapshot_error', label=label, error=repr(exc))

        stop = threading.Event()
        def sample_threads():
            try:
                write('native_threads', **thread_sample())
            except Exception as exc:
                write('native_thread_sample_error', error=repr(exc))
        def sample():
            while not stop.wait(5.):
                sample_threads()
        worker = threading.Thread(target=sample, name='render-native-sampler', daemon=True)
        originals = []
        app = getattr(sim, '_app', None)
        worker.start()
        try:
            sample_threads()
            # Instance-local wrappers keep the current SDK's full render behavior.
            for name in ('forward', 'set_setting', 'set_render_mode'):
                function = getattr(sim, name, None)
                if not callable(function):
                    timing.mark('render_method_unavailable', method=name)
                    continue
                owned = name in vars(sim)
                originals.append((name, owned, vars(sim).get(name)))
                def wrapped(*args, _function=function, _name=name, **kwargs):
                    metadata = dict(setting=str(args[0]), value=args[1]) if _name == 'set_setting' and len(args)>1 else {}
                    with timing.phase('render.'+_name, **metadata):
                        return _function(*args, **kwargs)
                setattr(sim, name, wrapped)
            if app is not None:
                sim._app = _AppProxy(app, timing, snapshot)
            else:
                timing.mark('render_method_unavailable', method='_app.update')
            # CUDA set_device is an ordinary Python function; preserve it on exit.
            from gr00t.rl.startup_timing import startup_methods
            import torch
            with startup_methods(((torch.cuda, ('set_device',), 'render.cuda'),)):
                yield
        finally:
            if app is not None:
                sim._app = app
            for name, owned, value in reversed(originals):
                if owned:
                    setattr(sim, name, value)
                else:
                    delattr(sim, name)
            stop.set()
            worker.join(timeout=1.)
            sample_threads()
    finally:
        if setup_token is not None:
            timing.end(setup_token, status='error')
        if settings is not None and previous_settings:
            try:
                settings.set('/plugins/carb.profiler-cpu.plugin/saveProfile', False)
                for key, value in previous_settings.items():
                    if value is None:
                        settings.destroy_item(key)
                    else:
                        settings.set(key, value)
            except Exception as exc:
                write('native_cpu_restore_error', error=repr(exc))
        if profiler is not None and previous_mask is not None:
            try:
                profiler.set_capture_mask(previous_mask)
            except Exception as exc:
                write('native_cpu_restore_error', error=repr(exc))
        if stats_extension_enabled_here:
            try:
                extension_manager.set_extension_enabled_immediate('omni.hydra.engine.stats', False)
            except Exception as exc:
                write('native_gpu_restore_error', error=repr(exc))
        native = Path(profile_path)
        write('native_cpu_file_status', file=profile_path, exists=native.exists(),
              bytes=native.stat().st_size if native.exists() else 0)
        timing.mark('render_diagnostics_end', path=str(output), native_cpu_trace=profile_path,
                    native_cpu_file_exists=native.exists())
        stream.close()


def startup_render_diagnostics(function):
    """Include postprocessing/history updates so native recording can drain."""
    if not enabled():
        return function
    @wraps(function)
    def measured(self, *args, **kwargs):
        with render_diagnostics(self.sim):
            return function(self, *args, **kwargs)
    return measured
