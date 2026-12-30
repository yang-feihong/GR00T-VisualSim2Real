"""Supervised clients for reusable manual-scene workers in all collection modes.

Only a completed job may release its client while retaining the worker. A lost
client, a task exception, a removed launch lease, or an explicit STOP invalidates
the worker. Jobs are serialized under a lock; phase, pool size, settings and
source fingerprint select compatible workers. A GPU slot retains only one
worker: switching configuration retires the previous idle service first.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from gr00t.rl.data_collection.cancellation import (
    CollectionCancelled, collection_stop_signals, shutdown_grace_s,
)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value)+'\n')
    temporary.replace(path)


def worker_key(command, environ):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--seed')
    parser.add_argument('--episode_seeds', nargs='+')
    parser.add_argument('--output_dir')
    parser.add_argument('--replay_source_dataset_dir')
    parser.add_argument('--batched_envs', type=int)
    parser.add_argument('--replay_render_batch_size', type=int, default=8)
    options, static = parser.parse_known_args(command[2:])
    replay = bool(options.replay_source_dataset_dir)
    binding = None
    if replay and options.episode_seeds:
        provenance = Path(options.replay_source_dataset_dir) / 'shards' / (
            'episode-seed' + options.episode_seeds[0]) / 'meta/simulation_provenance.json'
        if provenance.is_file():
            record = json.loads(provenance.read_text()).get('episodes', {}).get('0', {}).get('vlnverse_doorway') or {}
            binding = {name: record.get(name) for name in (
                'scene_provider', 'scene_id', 'original_scene_usd', 'source_prim',
                'manual_binding_version', 'hinge_parameters')}
    # A short final replay wave uses the existing pool's active prefix. Physics
    # batches still require an exact pool size; phases keep separate workers.
    pool_size = options.replay_render_batch_size if replay else options.batched_envs
    payload = [command[:2], static, bool(options.replay_source_dataset_dir),
               pool_size, options.replay_render_batch_size, binding,
               environ.get('CUDA_VISIBLE_DEVICES'), environ.get('AUTO_OPEN_SOURCE_FINGERPRINT'),
               environ.get('AUTO_OPEN_STARTUP_TIMING', '0'),
               environ.get('PYTORCH_ALLOC_CONF'), environ.get('PYTORCH_CUDA_ALLOC_CONF')]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


def requested_handoff(command, environ):
    """Opt future ranks into reuse without disturbing an already-running wave.

    The supervisor may publish this explicit control file inside its own batch
    cache. Existing processes never poll it; a new rank reads it before Kit.
    """
    if environ.get('AUTO_OPEN_PERSISTENT_SERVER_DIR'):
        return None
    cache = environ.get('AUTO_OPEN_DERIVED_CACHE_ROOT')
    if not cache:
        return None
    control = Path(cache) / 'manual_persistent_handoff.json'
    if not control.is_file():
        return None
    policy = json.loads(control.read_text())
    if int(environ.get('AUTO_OPEN_RANK_WAVE', '1')) < int(policy['from_wave']):
        return None
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--door_scene')
    parser.add_argument('--task_kind', default='door')
    options, _ = parser.parse_known_args(command[2:])
    if options.door_scene != 'manual' or options.task_kind != 'door':
        raise ValueError('Manual scene handoff cannot be applied to another scene or task')
    names = ('worker_root', 'derived_cache_root', 'source_fingerprint_sha256')
    if any(not policy.get(name) for name in names):
        raise ValueError('Incomplete manual scene handoff policy')
    if any(not Path(policy[name]).is_absolute() for name in names[:2]):
        raise ValueError('Manual scene handoff roots must be absolute')
    return policy


def process_identity(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if text[0] == 'Z' else text[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(metadata):
    return bool(metadata and metadata.get('identity') is not None
                and process_identity(metadata['pid']) == metadata['identity'])


def gpu_slot(command, environ):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--device', default='cuda:0')
    options, _ = parser.parse_known_args(command[2:])
    device = options.device
    visible = environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and device.startswith('cuda'):
        index = int(device.split(':')[1]) if ':' in device else 0
        devices = visible.split(',')
        if index >= len(devices) or not devices[index].strip():
            raise ValueError('Persistent worker device is outside CUDA_VISIBLE_DEVICES')
        return 'cuda:' + devices[index].strip()
    return device


@contextmanager
def client_lock(path, stop):
    from gr00t.rl.batch_workflow import check_launch_lease
    with path.open('a') as lock:
        while True:
            stop.raise_if_requested()
            check_launch_lease()
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(.2)
        yield


def retire_incompatible_workers(worker_root, current, slot, stop):
    """Called under the GPU lock, before publishing a new job or starting Kit."""
    from gr00t.rl.batch_workflow import check_launch_lease
    for path in sorted(worker_root.glob('*/worker.json')):
        other = path.parent
        if other == current:
            continue
        metadata = json.loads(path.read_text())
        if not alive(metadata):
            continue
        other_slot = metadata.get('gpu_slot')
        if other_slot is None:
            # Workers created before the slot guard recorded only PID/starttime.
            # Resolve their actual startup device; never infer it from a rank ID.
            try:
                proc = Path('/proc') / str(metadata['pid'])
                env = dict(item.split('=', 1) for item in
                           (proc/'environ').read_text().split('\0') if '=' in item)
                argv = (proc/'cmdline').read_text().rstrip('\0').split('\0')
                other_slot = gpu_slot(argv, env)
            except (FileNotFoundError, ProcessLookupError):
                continue
        if other_slot != slot or not alive(metadata):
            continue
        with (other/'client.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f'GPU {slot} still has an active legacy client: {other}')
            if list(other.glob('*.lease')):
                raise RuntimeError(f'GPU {slot} still has a leased legacy worker: {other}')
            (other/'STOP').touch()
            print(f'[persistent-scene] retiring idle worker_pid={metadata["pid"]} gpu={slot}', flush=True)
            try:
                os.killpg(metadata['pid'], signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + shutdown_grace_s()
            while alive(metadata) and time.monotonic() < deadline:
                stop.raise_if_requested()
                check_launch_lease()
                time.sleep(.1)
            if alive(metadata):
                os.killpg(metadata['pid'], signal.SIGKILL)
                deadline = time.monotonic() + 10
                while alive(metadata) and time.monotonic() < deadline:
                    stop.raise_if_requested()
                    check_launch_lease()
                    time.sleep(.1)
            if alive(metadata):
                raise RuntimeError(f'Previous GPU worker did not exit: {other}')


def client(command):
    with collection_stop_signals() as stop:
        return _client(command, stop)


def _client(command, stop):
    from gr00t.rl.batch_workflow import bind_rank_parent_lifetime, check_launch_lease
    bind_rank_parent_lifetime()
    worker_root = Path(os.environ['AUTO_OPEN_PERSISTENT_WORKER_ROOT'])
    root = worker_root/worker_key(command, os.environ)
    root.mkdir(parents=True, exist_ok=True)
    slot = gpu_slot(command, os.environ)
    slot_key = hashlib.sha256(slot.encode()).hexdigest()[:24]
    with client_lock(worker_root/f'gpu-{slot_key}.lock', stop), client_lock(root/'client.lock', stop):
        retire_incompatible_workers(worker_root, root, slot, stop)
        metadata_path = root/'worker.json'
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
        log = root/'worker.log'
        log_offset = log.stat().st_size if log.exists() else 0
        job = uuid.uuid4().hex
        request = root/f'{job}.request.json'
        done = root/f'{job}.done.json'
        heartbeat = root/f'{job}.lease'
        heartbeat.touch()
        rank_env = {name: os.environ.get(name) for name in
                    ('AUTO_OPEN_RANK', 'AUTO_OPEN_RANK_WAVE', 'AUTO_OPEN_RANK_STARTED_NS',
                     'AUTO_OPEN_STARTUP_TIMING_FILE', 'AUTO_OPEN_STARTUP_TIMING',
                     'AUTO_OPEN_RENDER_DIAGNOSTICS', 'AUTO_OPEN_RENDER_DIAGNOSTIC_CAPTURES',
                     'AUTO_OPEN_REPLAY_BENCHMARK_WINDOW', 'AUTO_OPEN_REPLAY_BENCHMARK_ROUNDS',
                     'COLLECTION_RESOURCE_TRACE', 'COLLECTION_SHUTDOWN_GRACE_S')}
        atomic_json(request, dict(argv=command[2:], rank_env=rank_env))
        if not alive(metadata):
            (root/'STOP').unlink(missing_ok=True)
            env = dict(os.environ, AUTO_OPEN_PERSISTENT_SERVER_DIR=str(root))
            for key in ('AUTO_OPEN_MANAGED_RANK_PARENT_PID', 'AUTO_OPEN_LAUNCH_LEASE'):
                env.pop(key, None)
            with log.open('a') as stream:
                process = subprocess.Popen(command, env=env, stdout=stream,
                                           stderr=subprocess.STDOUT, start_new_session=True)
            metadata = dict(pid=process.pid, identity=process_identity(process.pid), gpu_slot=slot)
            atomic_json(metadata_path, metadata)
        completed = False
        deadline = None
        try:
            while not done.exists():
                try:
                    check_launch_lease()
                except InterruptedError as error:
                    stop.request(str(error))
                if stop.requested:
                    (root/'STOP').touch()
                    if deadline is None:
                        deadline = time.monotonic()+shutdown_grace_s()
                        if alive(metadata):
                            try:
                                os.killpg(metadata['pid'], signal.SIGTERM)
                            except ProcessLookupError:
                                pass
                    if time.monotonic() >= deadline:
                        raise CollectionCancelled('Persistent worker abort publication timed out')
                if not alive(metadata):
                    if done.exists():
                        break
                    stop.raise_if_requested()
                    raise RuntimeError(f'Persistent worker exited; see {log}')
                heartbeat.touch()
                if log.exists():
                    with log.open() as stream:
                        stream.seek(log_offset)
                        output = stream.read()
                        log_offset = stream.tell()
                    if output:
                        print(output, end='', flush=True)
                time.sleep(.2)
            result = json.loads(done.read_text())
            completed = True
            if result.get('cancelled'):
                raise CollectionCancelled('Persistent worker finalized manual abort')
            if not result['ok']:
                raise RuntimeError(result['error'])
            if result.get('retired'):
                # A completed recording can outlive failed model cleanup. The
                # GPU lock stays held until the entire unsafe process is gone.
                deadline = time.monotonic()+shutdown_grace_s()
                while alive(metadata) and time.monotonic() < deadline:
                    stop.raise_if_requested()
                    check_launch_lease()
                    time.sleep(.1)
                if alive(metadata):
                    os.killpg(metadata['pid'], signal.SIGKILL)
                    deadline = time.monotonic()+10.
                    while alive(metadata) and time.monotonic() < deadline:
                        time.sleep(.1)
                if alive(metadata):
                    raise RuntimeError('Retired persistent worker did not exit')
                print('[persistent-scene] retired after completed batch: '+
                      '; '.join(result.get('retirement_reasons', [])), flush=True)
            stop.raise_if_requested()
            print(f'[persistent-scene] completed worker_pid={metadata["pid"]} job={job}', flush=True)
        finally:
            heartbeat.unlink(missing_ok=True)
            if stop.requested:
                (root/'STOP').touch()
            if not completed and alive(metadata):
                (root/'STOP').touch()
                try:
                    os.killpg(metadata['pid'], signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = deadline or time.monotonic()+shutdown_grace_s()
                while alive(metadata) and time.monotonic() < deadline:
                    time.sleep(.1)
                if alive(metadata):
                    os.killpg(metadata['pid'], signal.SIGKILL)


def serve():
    with collection_stop_signals() as stop:
        return _serve(stop)


def _serve(stop):
    from gr00t.rl.filesystem_lease import FileHeartbeat
    from gr00t.rl.apps.manipulation import prepare_arguments
    from gr00t.rl.data_collection.recording import prepare_recording_runtime
    from gr00t.rl.apps.runtime_cache import configure_derived_cache
    from legged_gym.utils.isaaclab_app import launch_app
    root = Path(os.environ['AUTO_OPEN_PERSISTENT_SERVER_DIR'])
    active = [None]

    def watchdog():
        progress = FileHeartbeat()
        stop_started = None
        while True:
            heartbeat = active[0]
            if heartbeat is not None:
                try:
                    expired = progress.age(heartbeat) > 120
                except FileNotFoundError:
                    expired = True
                if expired or (root/'STOP').exists():
                    if not stop.requested:
                        print('[persistent-scene] stop requested: '+
                              ('client heartbeat stopped changing' if expired else 'STOP file'), flush=True)
                    stop.request('persistent_client_lost' if expired else 'persistent_stop_file')
                if stop.requested:
                    if stop_started is None:
                        stop_started = time.monotonic()
                    if time.monotonic()-stop_started > shutdown_grace_s():
                        os._exit(143)
            time.sleep(1)

    threading.Thread(target=watchdog, daemon=True).start()
    launched = False
    idle_since = time.monotonic()
    while not (root/'STOP').exists() and not stop.requested:
        requests = sorted(root.glob('*.request.json'), key=lambda p: p.stat().st_mtime_ns)
        requests = [p for p in requests if not p.with_name(p.name.replace('.request.', '.done.')).exists()]
        if not requests:
            if time.monotonic()-idle_since > float(os.environ.get('AUTO_OPEN_PERSISTENT_IDLE_S', '3600')):
                break
            time.sleep(.2)
            continue
        request = requests[0]
        heartbeat = request.with_name(request.name.replace('.request.json', '.lease'))
        done = request.with_name(request.name.replace('.request.', '.done.'))
        # An abandoned queued request must never run in a later client session.
        if not heartbeat.exists():
            atomic_json(done, dict(ok=False, error='request owner abandoned the job'))
            continue
        active[0] = heartbeat
        try:
            job = json.loads(request.read_text())
            for name, value in job['rank_env'].items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            from gr00t.rl.startup_timing import reset_startup_timing
            reset_startup_timing()
            args = prepare_arguments(job['argv'])
            args._persistent_scene = True
            if args.door_scene != 'manual' or args.task_kind != 'door':
                raise ValueError('Persistent workers require manual Door232')
            if not launched:
                prepare_recording_runtime(video=args.collection_camera_mode != 'none')
                configure_derived_cache(args)
                launch_app(args)
                stop.install_signal_handlers()
                launched = True
            if args.replay_source_dataset_dir is not None:
                from gr00t.rl.auto_open.replay import run_trajectory_replay
                run_trajectory_replay(args)
            else:
                from gr00t.rl.auto_open.runtime import _run_batched
                from gr00t.rl.auto_open.controller import DoorController, Stage
                _run_batched(args, controller_cls=DoorController, stage_enum=Stage)
            stop.raise_if_requested()
            from gr00t.rl.startup_timing import get_startup_timing
            get_startup_timing().finish('persistent_job_finished')
            # One handoff per completed job/wave, never per simulation step or
            # completed seed. Keep the live scene/model while returning idle
            # scratch segments before another worker claims this GPU.
            from gr00t.rl.scene.resources import release_idle_torch_cache
            release_idle_torch_cache(args.device)
            from gr00t.rl.resource_trace import get_trace
            if get_trace() is not None:
                get_trace().close('persistent_job_finished')
            # Disarm the ownership watchdog BEFORE acknowledging completion.
            active[0] = None
            retirement = getattr(args, '_persistent_retire_reasons', [])
            atomic_json(done, dict(ok=True, pid=os.getpid(), retired=bool(retirement),
                                   retirement_reasons=retirement))
            if retirement:
                print('[persistent-scene] completed data retained; retiring unsafe scene: '+
                      '; '.join(retirement), flush=True)
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(0)
            idle_since = time.monotonic()
        except CollectionCancelled:
            from gr00t.rl.resource_trace import finish
            finish('manual_abort')
            active[0] = None
            atomic_json(done, dict(ok=False, cancelled=True, pid=os.getpid(), interruption=stop.details))
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(130)
        except BaseException:
            from gr00t.rl.resource_trace import finish
            finish('error')
            error = traceback.format_exc()
            print(error, flush=True)
            active[0] = None
            atomic_json(done, dict(ok=False, error=error))
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == '__main__':
    if sys.argv[1:2] != ['client'] or '--' not in sys.argv:
        raise SystemExit('Use persistent client -- <existing rank command>')
    try:
        client(sys.argv[sys.argv.index('--')+1:])
    except CollectionCancelled as error:
        print(f'[collection] {error}', flush=True)
        raise SystemExit(error.exit_code)
