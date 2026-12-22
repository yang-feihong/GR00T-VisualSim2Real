"""Supervised clients for reusable manual-scene canonical and replay workers.

Only a completed job may release its client while retaining the worker. A lost
client, a task exception, a removed launch lease, or an explicit STOP invalidates
the worker. Jobs are serialized under a lock; phase, pool size, settings and
source fingerprint select independent workers.
"""
import argparse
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
    options, static = parser.parse_known_args(command[2:])
    payload = [command[:2], static, bool(options.replay_source_dataset_dir),
               environ.get('CUDA_VISIBLE_DEVICES'), environ.get('AUTO_OPEN_SOURCE_FINGERPRINT')]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


def process_identity(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if text[0] == 'Z' else text[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def alive(metadata):
    return bool(metadata and metadata.get('identity') is not None
                and process_identity(metadata['pid']) == metadata['identity'])


def client(command):
    from gr00t.rl.batch_workflow import bind_rank_parent_lifetime, check_launch_lease
    bind_rank_parent_lifetime()
    def interrupted(signum, frame):
        raise InterruptedError(f'persistent client interrupted by signal {signum}')
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, interrupted)
    root = Path(os.environ['AUTO_OPEN_PERSISTENT_WORKER_ROOT'])/worker_key(command, os.environ)
    root.mkdir(parents=True, exist_ok=True)
    with (root/'client.lock').open('a') as lock:
        # Nonblocking acquisition keeps cancellation/lease checks live while queued.
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                check_launch_lease()
                time.sleep(.2)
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
                     'AUTO_OPEN_STARTUP_TIMING_FILE', 'COLLECTION_LIVE_JOURNAL', 'COLLECTION_RESOURCE_TRACE')}
        atomic_json(request, dict(argv=command[2:], rank_env=rank_env))
        if not alive(metadata):
            (root/'STOP').unlink(missing_ok=True)
            env = dict(os.environ, AUTO_OPEN_PERSISTENT_SERVER_DIR=str(root))
            for key in ('AUTO_OPEN_MANAGED_RANK_PARENT_PID', 'AUTO_OPEN_LAUNCH_LEASE'):
                env.pop(key, None)
            with log.open('a') as stream:
                process = subprocess.Popen(command, env=env, stdout=stream,
                                           stderr=subprocess.STDOUT, start_new_session=True)
            metadata = dict(pid=process.pid, identity=process_identity(process.pid))
            atomic_json(metadata_path, metadata)
        completed = False
        try:
            while not done.exists():
                check_launch_lease()
                if not alive(metadata):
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
            if not result['ok']:
                raise RuntimeError(result['error'])
            print(f'[persistent-scene] completed worker_pid={metadata["pid"]} job={job}', flush=True)
        finally:
            heartbeat.unlink(missing_ok=True)
            if not completed and alive(metadata):
                os.killpg(metadata['pid'], signal.SIGKILL)


def serve():
    from gr00t.rl.apps.manipulation import prepare_arguments
    from gr00t.rl.data_collection.recording import prepare_recording_runtime
    from gr00t.rl.apps.runtime_cache import configure_derived_cache
    from legged_gym.utils.isaaclab_app import launch_app
    root = Path(os.environ['AUTO_OPEN_PERSISTENT_SERVER_DIR'])
    active = [None]

    def watchdog():
        while True:
            heartbeat = active[0]
            if heartbeat is not None:
                try:
                    expired = time.time()-heartbeat.stat().st_mtime > 120
                except FileNotFoundError:
                    expired = True
                if expired or (root/'STOP').exists():
                    os._exit(143)
            time.sleep(1)

    threading.Thread(target=watchdog, daemon=True).start()
    launched = False
    idle_since = time.monotonic()
    while not (root/'STOP').exists():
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
            if args.door_scene != 'manual' or args.task_kind != 'door' or getattr(args, 'dagger', False):
                raise ValueError('Persistent workers require manual Door232 without DAgger')
            if not launched:
                prepare_recording_runtime(video=args.collection_camera_mode != 'none')
                configure_derived_cache(args)
                launch_app(args)
                launched = True
            if args.replay_source_dataset_dir is not None:
                from gr00t.rl.auto_open.replay import run_trajectory_replay
                run_trajectory_replay(args)
            else:
                from gr00t.rl.auto_open.runtime import _run_batched
                from gr00t.rl.scripts.doorman_auto_open import DoorController, Stage
                _run_batched(args, controller_cls=DoorController, stage_enum=Stage)
            from gr00t.rl.startup_timing import get_startup_timing
            get_startup_timing().finish('persistent_job_finished')
            from gr00t.rl.resource_trace import get_trace
            if get_trace() is not None:
                get_trace().close('persistent_job_finished')
            # Disarm the ownership watchdog BEFORE acknowledging completion.
            active[0] = None
            atomic_json(done, dict(ok=True, pid=os.getpid()))
            idle_since = time.monotonic()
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
    client(sys.argv[sys.argv.index('--')+1:])
