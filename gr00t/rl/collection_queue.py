"""Independent GPU workflows with one durable, task-specific seed allocator."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


class SeedAllocator:
    """Only the manager writes this journal; workers never share a database."""

    def __init__(self, root, *, task, start, end=None, batch_size=48, seeds=None, reserved=()):
        if start < 0 or batch_size < 1 or end is not None and end < start:
            raise ValueError('Invalid seed range or batch size')
        if seeds is not None and (not seeds or len(set(seeds)) != len(seeds)
                                  or any(s < start or end is not None and s > end for s in seeds)):
            raise ValueError('Explicit seeds must be unique and within the requested range')
        reserved = sorted([list(pair) for pair in reserved])
        if any(len(pair) != 2 or pair[0] < 0 or pair[1] < pair[0] for pair in reserved):
            raise ValueError('Invalid existing seed reservation')
        if seeds is not None and any(a <= seed <= b for seed in seeds for a, b in reserved):
            raise ValueError('Explicit seeds overlap existing reservations')
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock_file = (self.root / 'manager.lock').open('a')
        fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.lock = threading.Lock()
        self.path = self.root / 'queue.json'
        config = dict(task=task, start=start, end=end, batch_size=batch_size, seeds=seeds, reserved=reserved)
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
            if self.state['config'] != config:
                self.close()
                raise ValueError('Existing queue configuration differs; use its original configuration')
        else:
            self.state = dict(config=config, next_seed=start, next_offset=0, jobs=[])
            atomic_json(self.path, self.state)

    def close(self):
        self.lock_file.close()

    def claim(self, worker):
        with self.lock:
            if worker in self.state.get('retired_workers', []):
                return dict(state='stopped')
            # An unacknowledged allocation is never silently issued twice.
            unfinished = [j for j in self.state['jobs'] if j['worker'] == worker
                          and j['state'] == 'running']
            if unfinished:
                return dict(state='unacknowledged', job=unfinished[-1])
            c = self.state['config']
            if (self.root / 'STOP').exists():
                return dict(state='stopped')
            for job in self.state['jobs']:
                if (job['state'] == 'pending'
                        and worker in job.get('eligible_workers', [])):
                    job.update(worker=worker, state='running', claimed_at=time.time())
                    atomic_json(self.path, self.state)
                    return dict(state='allocated', job=job)
            if c['seeds'] is not None:
                offset = self.state['next_offset']
                seeds = c['seeds'][offset:offset + c['batch_size']]
                self.state['next_offset'] += len(seeds)
            else:
                start = self.state['next_seed']
                seeds = []
                while len(seeds) < c['batch_size'] and (c['end'] is None or start <= c['end']):
                    covered = next((b for a, b in c['reserved'] if a <= start <= b), None)
                    if covered is not None:
                        start = covered + 1
                        continue
                    seeds.append(start)
                    start += 1
                self.state['next_seed'] = start
            if not seeds:
                return dict(state='drained')
            job = dict(id=len(self.state['jobs']), worker=worker, task=c['task'],
                       seeds=seeds, state='running', claimed_at=time.time())
            self.state['jobs'].append(job)
            atomic_json(self.path, self.state)
            return dict(state='allocated', job=job)

    def reassign(self, job_id, *, reason, owner_stopped, eligible_workers):
        """Explicitly hand off an interrupted allocation without erasing its history."""
        with self.lock:
            if (type(job_id) is not int or not 0 <= job_id < len(self.state['jobs'])
                    or not reason or owner_stopped is not True
                    or not eligible_workers or len(set(eligible_workers)) != len(eligible_workers)):
                raise ValueError('Handoff requires a valid job, stopped owner, reason and unique eligible workers')
            original = self.state['jobs'][job_id]
            if original['state'] == 'complete' or 'recovery_of' in original:
                raise ValueError('Only original unfinished allocations may be handed off')
            existing = [j for j in self.state['jobs'] if j.get('recovery_of') == job_id]
            if existing:
                return dict(state=existing[0]['state'], job=existing[0], created=False)
            if original['state'] not in ('running', 'failed'):
                raise ValueError('Original allocation is not running or failed')
            if original['worker'] in eligible_workers:
                raise ValueError('Stopped owner cannot receive its handoff')
            at = time.time()
            recovery = dict(id=len(self.state['jobs']), task=original['task'],
                            seeds=list(original['seeds']), state='pending',
                            worker='pending_handoff', claimed_at=0, queued_at=at,
                            eligible_workers=list(eligible_workers), recovery_of=job_id,
                            original_worker=original['worker'], handoff_reason=reason)
            original['handoff_job_id'] = recovery['id']
            original['handoff_at'] = at
            if original['state'] == 'running':
                original.update(state='interrupted', state_before_handoff='running',
                                interrupted_at=at, interruption_reason=reason)
            retired = self.state.setdefault('retired_workers', [])
            if original['worker'] not in retired:
                retired.append(original['worker'])
            self.state['jobs'].append(recovery)
            atomic_json(self.path, self.state)
            return dict(state='pending', job=recovery, created=True)

    def finish(self, worker, job_id, exit_code, log):
        with self.lock:
            job = self.state['jobs'][job_id]
            if job['worker'] != worker:
                raise ValueError('Allocation belongs to another worker')
            if job['state'] != 'running':
                if job.get('exit_code') != exit_code:
                    raise ValueError('Conflicting completion acknowledgement')
                return dict(state=job['state'])
            job.update(state='complete' if exit_code == 0 else 'aborted' if exit_code in (130, 143) else 'failed',
                       exit_code=exit_code, log=log, completed_at=time.time())
            if exit_code in (130, 143):
                job['termination_reason'] = 'manual_abort'
            atomic_json(self.path, self.state)
            return dict(state=job['state'])


def make_server(allocator, port=0):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != '/status':
                self.send_error(404)
                return
            with allocator.lock:
                body = json.dumps(allocator.state).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            try:
                data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path == '/claim':
                    result = allocator.claim(data['worker'])
                elif self.path == '/finish':
                    result = allocator.finish(**data)
                elif self.path == '/reassign':
                    result = allocator.reassign(**data)
                else:
                    raise ValueError('Unknown queue operation')
                status = 200
            except (KeyError, ValueError, IndexError) as error:
                result, status = dict(error=str(error)), 400
            body = json.dumps(result).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def request(url, operation, **data):
    req = Request(url + '/' + operation, data=json.dumps(data).encode(),
                  headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=30) as response:
        return json.load(response)


def run_worker(url, gpu, worker, root, launcher, *, popen=subprocess.Popen):
    """One GPU owns both phases and requests more seeds only after publication."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    initialization_retries = int(os.environ.get('AUTO_OPEN_INITIALIZATION_RETRIES', '2'))
    if initialization_retries < 0:
        raise ValueError('AUTO_OPEN_INITIALIZATION_RETRIES must be nonnegative')
    active = None
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        if active is not None and active.poll() is None:
            try:
                os.killpg(active.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    saved = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        manager_pid = os.environ.get('AUTO_OPEN_QUEUE_MANAGER_PID')
        if manager_pid is not None:
            import ctypes

            if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
                raise OSError('Cannot bind GPU worker to its manager lifetime')
            if os.getppid() != int(manager_pid):
                raise InterruptedError('Collection manager already exited')
        while True:
            if stopping:
                return 130
            allocation = request(url, 'claim', worker=worker)
            if allocation['state'] in ('drained', 'stopped'):
                return 0
            if allocation['state'] != 'allocated':
                raise RuntimeError(f'Refusing to duplicate an unacknowledged workflow: {allocation}')
            job = allocation['job']
            seeds = job['seeds']
            log = root / f"job{job['id']:06d}_seeds{min(seeds)}-{max(seeds)}.log"
            environment = dict(os.environ, AUTO_OPEN_QUEUE_WORKER='1',
                               AUTO_OPEN_TASK=job['task'], GPU_IDS=str(gpu),
                               SEED_START=str(min(seeds)), SEED_END=str(max(seeds)),
                               EPISODE_SEEDS=','.join(map(str, seeds)),
                               MAX_ENVS_PER_RANK=str(len(seeds)))
            for key in ('DEBUG_SEEDS', 'REUSE_CANONICAL_ROOT', 'AUTO_OPEN_MANAGED_RANK_PARENT_PID'):
                environment.pop(key, None)
            atomic_json(root / 'status.json', dict(state='running', gpu=gpu, job=job, log=str(log)))
            print(f"[queue] worker={worker} gpu={gpu} job={job['id']} seeds={min(seeds)}-{max(seeds)}", flush=True)
            with log.open('xb') as output:
                attempts = []
                for attempt in range(initialization_retries + 1):
                    if stopping:
                        code = 130
                        break
                    offset = output.tell()
                    active = popen(['bash', str(launcher)], env=environment, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
                    code = active.wait()
                    active = None
                    if stopping and code < 0:
                        code = 130
                    output.flush()
                    if code == 0 or stopping or code in (130, 143):
                        break
                    from gr00t.rl.collection_recovery import initialization_retry_plan

                    with log.open('rb') as reader:
                        reader.seek(offset)
                        attempt_text = reader.read().decode(errors='replace')
                    plan = initialization_retry_plan(attempt_text, seeds, job['task'])
                    snapshot = log.with_name(log.stem + f'.attempt{attempt}.log')
                    shutil.copyfile(log, snapshot)
                    attempts.append(dict(attempt=attempt, exit_code=code,
                                         log=str(snapshot), plan=plan, at=time.time()))
                    atomic_json(log.with_suffix('.recovery.json'), dict(
                        job_id=job['id'], seeds=seeds, attempts=attempts,
                        maximum_retries=initialization_retries))
                    if plan is None or attempt == initialization_retries:
                        break
                    if plan['reuse_canonical'] is not None:
                        environment['REUSE_CANONICAL_ROOT'] = plan['reuse_canonical']
                    output.write((f"[queue] initialization retry {attempt + 1}/{initialization_retries}; "
                                  f"same job={job['id']}; canonical={plan['reuse_canonical']}\n").encode())
                    output.flush()
                    time.sleep(5)
            active = None
            result = request(url, 'finish', worker=worker, job_id=job['id'], exit_code=code, log=str(log))
            atomic_json(root / f"job{job['id']:06d}_receipt.json", dict(job=job, exit_code=code, log=str(log)))
            atomic_json(root / 'status.json', dict(state=result['state'], gpu=gpu, job=job, log=str(log)))
            if code:
                # Other GPUs keep working; this allocation remains visibly failed.
                return code
    finally:
        if active is not None and active.poll() is None:
            os.killpg(active.pid, signal.SIGTERM)
            try:
                from gr00t.rl.data_collection.cancellation import shutdown_grace_s
                active.wait(timeout=shutdown_grace_s()+40)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL)
                active.wait()
        for sig, handler in saved.items():
            signal.signal(sig, handler)


def run_manager(args):
    explicit = os.environ.get('EPISODE_SEEDS') or os.environ.get('DEBUG_SEEDS')
    seeds = list(map(int, explicit.split(','))) if explicit else None
    gpus = args.gpus.split(',')
    if not gpus or len(set(gpus)) != len(gpus) or any(not gpu.isdigit() for gpu in gpus):
        raise ValueError('GPU IDs must be distinct nonnegative integers')
    allocator = SeedAllocator(args.root, task=args.task, start=args.start,
                              end=args.end, batch_size=args.batch_size, seeds=seeds,
                              reserved=[list(map(int, value.split(':'))) for value in args.reserved_range])
    server = make_server(allocator, args.port)
    url = f'http://127.0.0.1:{server.server_port}'
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    atomic_json(Path(args.root) / 'manager.json', dict(pid=os.getpid(), url=url, task=args.task))
    workers = []
    cancelled = False

    def stop(signum, frame):
        raise InterruptedError('Collection manager stopped')

    saved = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    try:
        if args.serve_only:
            print(f'[queue] manager={url} task={args.task}', flush=True)
            while True:
                time.sleep(1)
        for gpu in gpus:
            name = f'gpu{gpu}'
            command = [sys.executable, '-m', 'gr00t.rl.collection_queue', 'worker', '--url', url,
                       '--gpu', gpu, '--worker', name, '--root', str(Path(args.root) / name),
                       '--launcher', str(args.launcher)]
            workers.append(subprocess.Popen(command, start_new_session=True,
                                           env=dict(os.environ, AUTO_OPEN_QUEUE_MANAGER_PID=str(os.getpid()))))
        # Poll every worker; a slow or failed GPU never gates another worker's claim.
        while any(p.poll() is None for p in workers):
            from gr00t.rl.batch_workflow import check_launch_lease
            check_launch_lease()
            if any(p.poll() in (130, 143) for p in workers):
                raise InterruptedError('GPU workflow manually aborted')
            time.sleep(.2)
        if any(p.returncode in (130, 143) for p in workers):
            raise InterruptedError('GPU workflow manually aborted')
        return int(any(p.returncode != 0 for p in workers))
    except InterruptedError as error:
        cancelled = True
        for sig in saved:
            signal.signal(sig, signal.SIG_IGN)
        (Path(args.root) / 'STOP').touch()
        atomic_json(Path(args.root) / 'interruption.json', dict(
            execution_status='aborted', termination_reason='manual_abort', source=str(error)))
        return 130
    finally:
        for process in workers:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in workers:
            try:
                from gr00t.rl.data_collection.cancellation import shutdown_grace_s
                process.wait(timeout=shutdown_grace_s()+60 if cancelled else 25)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        try:
            server.shutdown()
            server.server_close()
            if cancelled:
                for job in allocator.state['jobs']:
                    if job['state'] == 'running':
                        job.update(state='aborted', exit_code=130, completed_at=time.time(),
                                   termination_reason='manual_abort')
                atomic_json(allocator.path, allocator.state)
        finally:
            allocator.close()
            for sig, handler in saved.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    manager = sub.add_parser('manager')
    manager.add_argument('--root', type=Path, required=True)
    manager.add_argument('--task', choices=['door', 'pick_basket', 'pick_external', 'place_external'], required=True)
    manager.add_argument('--start', type=int, required=True)
    manager.add_argument('--end', type=int)
    manager.add_argument('--batch-size', type=int, default=48)
    manager.add_argument('--reserved-range', action='append', default=[], metavar='START:END',
                         help='Seeds already owned by an existing workflow, inclusive')
    manager.add_argument('--gpus', default='0')
    manager.add_argument('--port', type=int, default=0)
    manager.add_argument('--serve-only', action='store_true')
    manager.add_argument('--launcher', type=Path, default=Path(__file__).parent / 'scripts/run_auto_open.sh')
    worker = sub.add_parser('worker')
    worker.add_argument('--url', required=True)
    worker.add_argument('--gpu', required=True)
    worker.add_argument('--worker', required=True)
    worker.add_argument('--root', type=Path, required=True)
    worker.add_argument('--launcher', type=Path, default=Path(__file__).parent / 'scripts/run_auto_open.sh')
    args = parser.parse_args()
    if args.command == 'worker':
        return run_worker(args.url, args.gpu, args.worker, args.root, args.launcher)
    return run_manager(args)


if __name__ == '__main__':
    sys.exit(main())
