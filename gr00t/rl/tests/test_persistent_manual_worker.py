"""Exercise the real client transport without starting Kit."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from gr00t.rl.auto_open.persistent import alive, worker_key


def command(seed=0, output='/first', replay=None, count=2):
    result = [sys.executable, '/entry.py', '--door_scene', 'manual', '--batched_envs', str(count),
              '--seed', str(seed), '--episode_seeds', str(seed), str(seed+1), '--output_dir', output]
    return result + (['--replay_source_dataset_dir', replay] if replay else [])


def test_worker_identity_retains_only_compatible_scenes():
    env = dict(CUDA_VISIBLE_DEVICES='0', AUTO_OPEN_SOURCE_FINGERPRINT='one')
    assert worker_key(command(), env) == worker_key(command(12, '/second'), env)
    assert worker_key(command(replay='/a'), env) == worker_key(command(12, replay='/b'), env)
    assert worker_key(command(), env) != worker_key(command(replay='/a'), env)
    assert worker_key(command(), env) != worker_key(command(count=3), env)
    assert worker_key(command(), env) != worker_key(command(), dict(env, AUTO_OPEN_SOURCE_FINGERPRINT='two'))
    assert worker_key(command(), env) != worker_key(command(), dict(env, CUDA_VISIBLE_DEVICES='1'))
    assert not alive(dict(pid=999999999, identity=None))


def test_two_clients_reuse_worker_and_keep_job_outputs_separate(tmp_path):
    fake = tmp_path/'worker.py'
    fake.write_text('''import json,os,time
from pathlib import Path
root=Path(os.environ['AUTO_OPEN_PERSISTENT_SERVER_DIR'])
while not (root/'STOP').exists():
 for p in root.glob('*.request.json'):
  done=p.with_name(p.name.replace('.request.','.done.'))
  if not done.exists():
   job=json.loads(p.read_text())
   argv=job['argv'];out=Path(argv[argv.index('--output_dir')+1]);out.mkdir(parents=True)
   (out/'receipt.json').write_text(json.dumps(dict(pid=os.getpid(),argv=argv)))
   done.write_text(json.dumps(dict(ok=True,pid=os.getpid())))
 time.sleep(.02)
''')
    env = dict(os.environ, AUTO_OPEN_PERSISTENT_WORKER_ROOT=str(tmp_path/'workers'),
               AUTO_OPEN_SOURCE_FINGERPRINT='test')
    for name in ('AUTO_OPEN_MANAGED_RANK_PARENT_PID', 'AUTO_OPEN_LAUNCH_LEASE'):
        env.pop(name, None)
    try:
        for seed in (0, 2):
            cmd = command(seed, str(tmp_path/f'batch{seed}'))
            cmd[1] = str(fake)
            run = subprocess.run([sys.executable, '-m', 'gr00t.rl.auto_open.persistent', 'client', '--', *cmd],
                                 env=env, capture_output=True, text=True, timeout=15)
            assert run.returncode == 0, run.stdout+run.stderr
        receipts = [json.loads((tmp_path/f'batch{s}'/'receipt.json').read_text()) for s in (0, 2)]
        assert receipts[0]['pid'] == receipts[1]['pid']
        assert receipts[0]['argv'] != receipts[1]['argv']
        assert len(list((tmp_path/'workers').glob('*/worker.json'))) == 1
    finally:
        for path in (tmp_path/'workers').glob('*/worker.json'):
            metadata = json.loads(path.read_text())
            if alive(metadata):
                os.killpg(metadata['pid'], signal.SIGKILL)
