"""Completed batches survive model cleanup errors without reusing unsafe scenes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

from gr00t.rl.auto_open.persistent import alive
from gr00t.rl.data_collection.scene_retirement import (
    SceneRetirementRequired, retire_after_completed_batch,
)


def test_only_model_resource_cleanup_can_retire_a_completed_resident_batch():
    args = SimpleNamespace(_persistent_scene=True)
    cleanup = SceneRetirementRequired('model service unreachable during release')
    assert retire_after_completed_batch(args, [cleanup])
    assert args._persistent_retire_reasons == [str(cleanup)]
    assert not retire_after_completed_batch(args, [])
    assert not retire_after_completed_batch(args, [cleanup, OSError('video finalization failed')])
    assert not retire_after_completed_batch(SimpleNamespace(), [cleanup])


def test_retired_completion_waits_for_exit_then_next_batches_reuse_a_fresh_process(tmp_path):
    script = tmp_path/'worker.py'
    script.write_text('''import json,os,time
from pathlib import Path
root=Path(os.environ['AUTO_OPEN_PERSISTENT_SERVER_DIR'])
while not (root/'STOP').exists():
 for request in root.glob('*.request.json'):
  done=request.with_name(request.name.replace('.request.','.done.'))
  if done.exists():continue
  args=json.loads(request.read_text())['argv']
  output=Path(args[args.index('--output_dir')+1]);output.mkdir(parents=True)
  retired=args[args.index('--seed')+1]=='0'
  (output/'receipt.json').write_text(json.dumps(dict(pid=os.getpid())))
  done.write_text(json.dumps(dict(ok=True,retired=retired,retirement_reasons=['release failed'])))
  if retired:
   time.sleep(.2)
   os._exit(0)
 time.sleep(.02)
''')
    env = dict(os.environ, AUTO_OPEN_PERSISTENT_WORKER_ROOT=str(tmp_path/'workers'),
               AUTO_OPEN_SOURCE_FINGERPRINT='retirement-test', CUDA_VISIBLE_DEVICES='0')
    for name in ('AUTO_OPEN_MANAGED_RANK_PARENT_PID', 'AUTO_OPEN_LAUNCH_LEASE'):
        env.pop(name, None)

    def run(seed):
        output = tmp_path/str(seed)
        command = [sys.executable, str(script), '--door_scene', 'manual', '--batched_envs', '8',
                   '--seed', str(seed), '--episode_seeds', *map(str, range(seed,seed+8)),
                   '--output_dir', str(output)]
        result = subprocess.run([sys.executable, '-m', 'gr00t.rl.auto_open.persistent',
                                 'client', '--', *command], env=env, capture_output=True,
                                text=True, timeout=15)
        assert result.returncode == 0, result.stdout+result.stderr
        return json.loads((output/'receipt.json').read_text())['pid']

    try:
        first = run(0)
        record = next(json.loads(p.read_text()) for p in (tmp_path/'workers').glob('*/worker.json'))
        assert record['pid'] == first and not alive(record)
        second = run(8)
        assert second != first
        assert run(16) == second
    finally:
        for path in (tmp_path/'workers').glob('*/worker.json'):
            record = json.loads(path.read_text())
            if alive(record):
                os.killpg(record['pid'], signal.SIGKILL)
