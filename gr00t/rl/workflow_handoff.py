"""Select an immutable launcher only at a new queue allocation boundary."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time

if __package__:
    from .filesystem_lease import FileHeartbeat
else:
    from filesystem_lease import FileHeartbeat


def select(policy_path, environ, *, current_launcher=None, wait=time.sleep):
    policy_path=Path(policy_path)
    if environ.get('AUTO_OPEN_QUEUE_WORKER')!='1' or not policy_path.is_file():
        return None
    gpu=environ.get('GPU_IDS','')
    seeds=sorted(int(s) for s in environ.get('EPISODE_SEEDS','').split(',') if s)
    parent=os.getppid()
    warned=False
    heartbeat=FileHeartbeat()
    while True:
        policy=json.loads(policy_path.read_text())
        if (gpu not in policy['gpus'] or not seeds
                or seeds in policy.get('preserved_allocations',[])):
            return None
        if policy['state']=='ready':
            break
        if policy['state']!='preparing':
            raise RuntimeError('Code handoff policy is not ready: '+policy['state'])
        if not warned:
            print('[workflow] next canonical waits for verified code snapshot',file=sys.stderr,flush=True)
            warned=True
        if os.getppid()!=parent or parent==1:
            raise RuntimeError('Workflow owner exited before code handoff')
        lease=environ.get('AUTO_OPEN_LAUNCH_LEASE')
        if lease:
            try:
                expired=not Path(lease).is_file() or heartbeat.age(lease)>120
            except FileNotFoundError:
                expired=True
            if expired:
                raise RuntimeError('Workflow lease expired before code handoff')
        wait(1)
    launcher=Path(policy['launcher'])
    if not launcher.is_absolute() or not launcher.is_file():
        raise ValueError('Snapshot launcher must be an existing absolute file')
    marker=json.loads((launcher.parents[3]/'.code_snapshot.json').read_text())
    if marker['snapshot_commit']!=policy['snapshot_commit']:
        raise ValueError('Code snapshot identity does not match handoff')
    if hashlib.sha256(launcher.read_bytes()).hexdigest()!=policy['launcher_sha256']:
        raise ValueError('Snapshot launcher content changed')
    if current_launcher is not None and launcher.resolve() == Path(current_launcher).resolve():
        return None
    return str(launcher)


if __name__=='__main__':
    launcher=select(sys.argv[1],os.environ,current_launcher=sys.argv[2])
    if launcher:
        policy=json.loads(Path(sys.argv[1]).read_text())
        seeds=sorted(map(int,os.environ['EPISODE_SEEDS'].split(',')))
        queue=Path(os.environ['AUTO_OPEN_QUEUE_ROOT'])
        receipt=dict(state='routed_at_allocation_boundary',gpu=os.environ['GPU_IDS'],seeds=seeds,
                     snapshot_commit=policy['snapshot_commit'],launcher=launcher,unix_s=time.time())
        path=queue/('gpu'+os.environ['GPU_IDS'])/('code_handoff_seed%d.json'%min(seeds))
        temporary=path.with_suffix('.pending');temporary.write_text(json.dumps(receipt,indent=2)+'\n');temporary.replace(path)
        print(launcher)
