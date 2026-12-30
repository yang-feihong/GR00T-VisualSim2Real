"""Exercise the real client transport without starting Kit."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from gr00t.rl.data_collection.episode import EpisodeReader

from gr00t.rl.auto_open.persistent import alive, gpu_slot, requested_handoff, worker_key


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
    assert worker_key(command(), env) != worker_key(command(), dict(env, AUTO_OPEN_STARTUP_TIMING='1'))
    assert worker_key(command(), env) != worker_key(command(), dict(env, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
    assert worker_key(command(), env) != worker_key(command(), dict(env, PYTORCH_ALLOC_CONF='expandable_segments:True'))
    assert not alive(dict(pid=999999999, identity=None))


@pytest.mark.parametrize('camera,dagger', [('none', False), ('six', False), ('dual', False), ('dual', True)])
def test_all_manual_modes_reuse_compatible_seeds_but_not_other_camera_or_model_settings(camera, dagger):
    env = dict(CUDA_VISIBLE_DEVICES='0', AUTO_OPEN_SOURCE_FINGERPRINT='one')
    options = ['--collection_camera_mode', camera] + (['--dagger'] if dagger else [])
    first = command() + options
    second = command(12, '/next') + options
    assert worker_key(first, env) == worker_key(second, env)
    changed = command(12, '/next') + ['--collection_camera_mode', 'other']
    assert worker_key(first, env) != worker_key(changed, env)


@pytest.mark.parametrize('mode', ['canonical', 'debug', 'replay', 'online', 'dagger'])
def test_two_manual_batches_keep_scene_robot_and_cameras_but_refresh_episode_state(tmp_path, monkeypatch, mode):
    import torch
    from pxr import Usd, UsdGeom, UsdLux, UsdPhysics
    from gr00t.rl.auto_open import manual_session
    from gr00t.rl.manual_doors import physics
    from gr00t.rl.auto_open.io import door_asset_stage_snapshot
    from gr00t.rl.simulator.isaacsim.scene_brightness import randomize_scene_brightness
    from gr00t.rl.tests.test_shared_door_dynamics import fixture

    stage = Usd.Stage.CreateInMemory()
    roots, targets = [], []
    for row in range(2):
        root = f'/World/envs/env_{row}/ManualScene'
        UsdGeom.Xform.Define(stage, root)
        UsdLux.SphereLight.Define(stage, root+'/Light').CreateExposureAttr(0.)
        target = root+'/CentralEntrance/Door232'
        fixture(stage, target)
        fixed = UsdPhysics.FixedJoint.Define(stage, target+'/source_frame/fixed_joint')
        fixed.CreateLocalPos0Attr((0., 0., 0.))
        fixed.CreateBody1Rel().SetTargets([target+'/source_frame'])
        physics.author_episode_dynamics(stage, target, 100+row)
        roots.append((root, '/source.usda')); targets.append(target)
    env = SimpleNamespace(num_envs=2, sim=SimpleNamespace(stage=stage),
        cfg=SimpleNamespace(seed=100, vlnverse_episode_seeds=[100,101], scene_mechanism_targets=targets),
        scene=SimpleNamespace(env_origins=torch.zeros(2,3)),
        vlnverse_doorways=[dict(center=[0.,0.,0.]) for _ in roots],
        scene_brightness=randomize_scene_brightness(stage, roots, [100,101]),
        scene_assembly=SimpleNamespace(roots=roots), robot=object(), door=object(),
        _doorman_rejected_reset_valid=torch.ones(2,dtype=torch.bool))
    runner = SimpleNamespace(env=env, rgb_camera_manager=object(), _reset_timing_stats=lambda: None)
    calls = []
    monkeypatch.setattr(manual_session, '_runner', None)
    monkeypatch.setattr(manual_session, '_batch', 0)
    monkeypatch.setattr(physics, 'sync_retained_dynamics', lambda env, count: calls.append(('sync',count)))
    def factory(args):
        calls.append(('factory',args.seed));return runner
    def args(seed):
        return SimpleNamespace(_persistent_scene=True, door_scene='manual', task_kind='door',
            dagger=mode=='dagger', seed=seed, episode_seeds=[seed,seed+1],
            replay_source_dataset_dir=tmp_path/'canonical' if mode=='replay' else None,
            output_dir=tmp_path/str(seed), clear_stage_on_close=False)
    first = args(100)
    assert manual_session.acquire_runner(first, factory) is runner
    cameras = runner.rgb_camera_manager
    original = stage.GetPrimAtPath(targets[0]).GetCustomDataByKey('handleDriveStiffness')
    second = args(200)
    if mode == 'replay':
        second.doorman_source_asset_snapshots=[]
        for row,target in enumerate(targets):
            physics.author_episode_dynamics(stage,target,200+row)
            second.doorman_source_asset_snapshots.append(door_asset_stage_snapshot(stage,stage.GetPrimAtPath(target)))
            physics.author_episode_dynamics(stage,target,100+row)
    assert manual_session.acquire_runner(second, factory) is runner
    assert runner.rgb_camera_manager is cameras
    assert env.cfg.vlnverse_episode_seeds == [200,201]
    assert not env._doorman_rejected_reset_valid.any()
    assert stage.GetPrimAtPath(targets[0]).GetCustomDataByKey('handleDriveStiffness') != original
    assert calls == [('factory',100),('sync',2)]
    receipt=json.loads((second.output_dir/'persistent_scene.json').read_text())
    assert receipt['scene_reused'] and receipt['scene_identity']==id(stage)
    assert receipt['robot_identity']==id(env.robot) and receipt['seeds']==[200,201]


def test_gpu_slot_follows_visible_device_mapping():
    assert gpu_slot(command(), {'CUDA_VISIBLE_DEVICES': '3'}) == 'cuda:3'
    assert gpu_slot(command()+['--device', 'cuda:1'], {'CUDA_VISIBLE_DEVICES': '3,5'}) == 'cuda:5'
    assert gpu_slot(command(), {}) == 'cuda:0'
    with pytest.raises(ValueError, match='outside'):
        gpu_slot(command()+['--device', 'cuda:1'], {'CUDA_VISIBLE_DEVICES': '3'})


def test_phase_switch_retires_only_same_gpu_and_keeps_replay_reuse(tmp_path):
    fake = tmp_path/'worker.py'
    fake.write_text('''import json,os,time
from pathlib import Path
root=Path(os.environ['AUTO_OPEN_PERSISTENT_SERVER_DIR'])
while not (root/'STOP').exists():
 for p in root.glob('*.request.json'):
  done=p.with_name(p.name.replace('.request.','.done.'))
  if not done.exists():
   argv=json.loads(p.read_text())['argv'];out=Path(argv[argv.index('--output_dir')+1]);out.mkdir(parents=True)
   (out/'receipt.json').write_text(json.dumps(dict(pid=os.getpid())))
   done.write_text(json.dumps(dict(ok=True,pid=os.getpid())))
 time.sleep(.02)
''')
    env = dict(os.environ, AUTO_OPEN_PERSISTENT_WORKER_ROOT=str(tmp_path/'workers'),
               AUTO_OPEN_SOURCE_FINGERPRINT='phase-test')
    for name in ('AUTO_OPEN_MANAGED_RANK_PARENT_PID', 'AUTO_OPEN_LAUNCH_LEASE'):
        env.pop(name, None)

    def run(label, gpu, replay=None):
        cmd = command(output=str(tmp_path/label), replay=replay)
        cmd[1] = str(fake)
        result = subprocess.run([sys.executable, '-m', 'gr00t.rl.auto_open.persistent', 'client', '--', *cmd],
            env=dict(env, CUDA_VISIBLE_DEVICES=gpu), capture_output=True, text=True, timeout=15)
        assert result.returncode == 0, result.stdout+result.stderr
        return json.loads((tmp_path/label/'receipt.json').read_text())['pid']

    def metadata(pid):
        return next(json.loads(p.read_text()) for p in (tmp_path/'workers').glob('*/worker.json')
                    if json.loads(p.read_text())['pid'] == pid)

    try:
        physics = run('physics', '0')
        other = run('other-gpu', '1')
        # Exercise upgrade from the old PID-only metadata as well.
        for path in (tmp_path/'workers').glob('*/worker.json'):
            record = json.loads(path.read_text())
            record.pop('gpu_slot', None)
            path.write_text(json.dumps(record))
        replay = run('replay', '0', '/source')
        assert not alive(metadata(physics))
        assert alive(metadata(other))
        assert replay != physics
        assert run('replay-tail', '0', '/source') == replay
        assert run('physics-next', '0') != physics
        assert not alive(metadata(replay))
        assert alive(metadata(other))
    finally:
        for path in (tmp_path/'workers').glob('*/worker.json'):
            record = json.loads(path.read_text())
            if alive(record):
                os.killpg(record['pid'], signal.SIGKILL)


def test_waiting_phase_client_cancellation_preserves_active_worker(tmp_path):
    fake = tmp_path/'worker.py'
    fake.write_text('''import json,os,time
from pathlib import Path
root=Path(os.environ['AUTO_OPEN_PERSISTENT_SERVER_DIR'])
p=next(root.glob('*.request.json'))
(root/'ready').touch()
while not (root/'release').exists():time.sleep(.02)
p.with_name(p.name.replace('.request.','.done.')).write_text(json.dumps(dict(ok=True)))
while not (root/'STOP').exists():time.sleep(.02)
''')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0',
               AUTO_OPEN_PERSISTENT_WORKER_ROOT=str(tmp_path/'workers'),
               AUTO_OPEN_SOURCE_FINGERPRINT='slot-test')
    for name in ('AUTO_OPEN_MANAGED_RANK_PARENT_PID', 'AUTO_OPEN_LAUNCH_LEASE'):
        env.pop(name, None)

    def launch(replay=None):
        cmd = command(output=str(tmp_path/'output'), replay=replay)
        cmd[1] = str(fake)
        return subprocess.Popen([sys.executable, '-m', 'gr00t.rl.auto_open.persistent', 'client', '--', *cmd],
                                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    active = launch()
    waiting = None
    try:
        deadline = time.monotonic()+15
        while not list((tmp_path/'workers').glob('*/ready')):
            assert active.poll() is None
            assert time.monotonic() < deadline
            time.sleep(.02)
        root = next((tmp_path/'workers').glob('*/ready')).parent
        metadata = json.loads((root/'worker.json').read_text())
        waiting = launch('/canonical')
        replay_root = tmp_path/'workers'/worker_key(
            [sys.executable, str(fake), *command(replay='/canonical')[2:]], env)
        while not (replay_root/'client.lock').exists():
            # The per-key directory exists before waiting on the GPU slot.
            # The client lock itself is acquired only after that slot.
            if replay_root.exists():
                break
            assert waiting.poll() is None
            assert time.monotonic() < deadline
            time.sleep(.02)
        assert not (replay_root/'worker.json').exists()
        waiting.send_signal(signal.SIGTERM)
        assert waiting.wait(timeout=15) == 130
        assert alive(metadata)
        assert active.poll() is None
        assert not (root/'STOP').exists()
        assert list(root.glob('*.lease'))
        (root/'release').touch()
        assert active.wait(timeout=15) == 0
    finally:
        for process in (active, waiting):
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()
        for path in (tmp_path/'workers').glob('*/worker.json'):
            record = json.loads(path.read_text())
            if alive(record):
                os.killpg(record['pid'], signal.SIGKILL)


def test_replay_tail_reuses_pool_but_recorded_physics_versions_do_not(tmp_path):
    env = dict(CUDA_VISIBLE_DEVICES='0', AUTO_OPEN_SOURCE_FINGERPRINT='one')
    first = command(replay=str(tmp_path/'old'), count=8)
    tail = command(12, replay=str(tmp_path/'old'), count=7)
    assert worker_key(first, env) == worker_key(tail, env)
    for root, seed, version in [('old', 0, 'v5'), ('old', 12, 'v5'), ('new', 0, 'v6')]:
        path = tmp_path/root/f'shards/episode-seed{seed}/meta/simulation_provenance.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'episodes': {'0': {'vlnverse_doorway': {
            'scene_provider': 'manual', 'manual_binding_version': version}}}}))
    assert worker_key(first, env) == worker_key(tail, env)
    assert worker_key(first, env) != worker_key(command(replay=str(tmp_path/'new'), count=8), env)


def test_handoff_starts_only_on_requested_new_wave(tmp_path):
    env = dict(AUTO_OPEN_DERIVED_CACHE_ROOT=str(tmp_path), AUTO_OPEN_RANK_WAVE='1')
    assert requested_handoff(command(), env) is None
    policy = dict(from_wave=2, worker_root=str(tmp_path/'workers'),
                  derived_cache_root=str(tmp_path/'derived'), source_fingerprint_sha256='current')
    (tmp_path/'manual_persistent_handoff.json').write_text(json.dumps(policy))
    assert requested_handoff(command(), env) is None
    env['AUTO_OPEN_RANK_WAVE'] = '2'
    assert requested_handoff(command(), env) == policy
    assert requested_handoff(command(), dict(env, AUTO_OPEN_PERSISTENT_SERVER_DIR='/worker')) is None
    other = command()
    other[other.index('manual')] = 'vlnverse'
    with pytest.raises(ValueError, match='another scene'):
        requested_handoff(other, env)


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


def test_short_replay_wave_reuses_scene_and_restores_snapshot_and_brightness(tmp_path, monkeypatch):
    import torch
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics
    from gr00t.rl.auto_open import manual_session
    from gr00t.rl.simulator.isaacsim.scene_brightness import randomize_scene_brightness

    stage = Usd.Stage.CreateInMemory()
    roots = []
    targets = []
    for row in range(2):
        root = f'/World/env_{row}/ManualScene'
        UsdGeom.Xform.Define(stage, root)
        UsdLux.SphereLight.Define(stage, root+'/Light').CreateExposureAttr(0.)
        target = root+'/Door232'
        UsdGeom.Xform.Define(stage, target)
        fixed = UsdPhysics.FixedJoint.Define(stage, target+'/source_frame/fixed_joint')
        fixed.CreateLocalPos0Attr(Gf.Vec3f(0.))
        fixed.CreateBody1Rel().SetTargets([target+'/source_frame'])
        roots.append((root, '/source.usda'))
        targets.append(target)
    brightness = randomize_scene_brightness(stage, roots, [100, 101])
    env = SimpleNamespace(num_envs=2, sim=SimpleNamespace(stage=stage),
        cfg=SimpleNamespace(vlnverse_episode_seeds=[100, 101], scene_mechanism_targets=targets),
        vlnverse_doorways=[{'center': [1., 2., 0.]} for _ in roots],
        scene=SimpleNamespace(env_origins=torch.tensor([[0., 0., 0.], [250., 0., 0.]])),
        scene_brightness=brightness, scene_assembly=SimpleNamespace(roots=roots), robot=object(), door=object())
    layer = Sdf.Layer.CreateAnonymous()
    stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
    runner = SimpleNamespace(env=env, _episode_appearance_layer=layer, _reset_timing_stats=lambda: None)
    monkeypatch.setattr(manual_session, '_runner', runner)
    monkeypatch.setattr(manual_session, '_batch', 0)
    snapshot = dict(stage_prim_path='/CanonicalDoor', prims=[
        dict(path='/CanonicalDoor', type='Xform', attributes={}, relationships={}, custom_data={'seed_marker': 200}),
        dict(path='/CanonicalDoor/source_frame', type='', attributes={}, relationships={}),
        dict(path='/CanonicalDoor/source_frame/fixed_joint', type='PhysicsFixedJoint',
             attributes={'physics:localPos0': [999., 999., 0.]},
             relationships={'physics:body1': ['/CanonicalDoor/source_frame']})])
    new_brightness = randomize_scene_brightness(stage, roots[:1], [200])
    args = SimpleNamespace(_persistent_scene=True, door_scene='manual', task_kind='door',
        episode_seeds=[200], seed=200, replay_source_dataset_dir=tmp_path/'canonical',
        scene_brightness_records=new_brightness, doorman_source_asset_snapshots=[snapshot], output_dir=tmp_path/'logs')
    def unexpected_factory(args):
        pytest.fail('A short replay wave must retain the existing scene')
    from gr00t.rl.manual_doors import physics
    synced = []
    monkeypatch.setattr(physics, 'sync_retained_dynamics', lambda env, count: synced.append(count))
    assert manual_session.acquire_runner(args, unexpected_factory) is runner
    assert synced == [1]
    assert stage.GetPrimAtPath(targets[0]).GetCustomDataByKey('seed_marker') == 200
    fixed = UsdPhysics.FixedJoint(stage.GetPrimAtPath(targets[0]+'/source_frame/fixed_joint'))
    assert fixed.GetLocalPos0Attr().Get() == Gf.Vec3f(1., 2., 0.)
    assert env.cfg.vlnverse_episode_seeds == [200, 101]
    assert [r['episode_seed'] for r in env.scene_brightness] == [200, 101]
    receipt = json.loads((tmp_path/'logs/persistent_scene.json').read_text())
    assert receipt['scene_reused'] is True
    assert (receipt['active_environments'], receipt['pool_environments']) == (1, 2)


def test_cancelled_client_keeps_ownership_until_worker_publishes(tmp_path):
    fake = tmp_path/'worker.py'
    fake.write_text('''import os,time
from pathlib import Path
from gr00t.rl.auto_open.persistent import atomic_json
from gr00t.rl.data_collection.cancellation import collection_stop_signals
from gr00t.rl.data_collection.terminal_writer import TerminalEpisodeWriter
from gr00t.rl.tests.test_collection_cancellation import captured_episode
root=Path(os.environ['AUTO_OPEN_PERSISTENT_SERVER_DIR'])
with collection_stop_signals() as stop:
 request=next(root.glob('*.request.json'))
 heartbeat=request.with_name(request.name.replace('.request.json','.lease'))
 (root/'ready').touch()
 while not stop.requested:time.sleep(.02)
 previous=heartbeat.stat().st_mtime_ns
 time.sleep(.4)
 assert heartbeat.exists() and heartbeat.stat().st_mtime_ns != previous
 writer=TerminalEpisodeWriter(root/'logs')
 writer.submit(1000,captured_episode(1000),dataset_dir=root/'shard',
  writer_kwargs=dict(simulation_provenance=dict(camera_mode='none')),
  interruption=stop.episode('GRASP',3))
 writer.close()
 atomic_json(request.with_name(request.name.replace('.request.','.done.')),dict(ok=False,cancelled=True))
''')
    env = dict(os.environ, AUTO_OPEN_PERSISTENT_WORKER_ROOT=str(tmp_path/'workers'),
               AUTO_OPEN_SOURCE_FINGERPRINT='abort-test', COLLECTION_SHUTDOWN_GRACE_S='5')
    for name in ('AUTO_OPEN_MANAGED_RANK_PARENT_PID', 'AUTO_OPEN_LAUNCH_LEASE'):
        env.pop(name, None)
    cmd = command(output=str(tmp_path/'output'))
    cmd[1] = str(fake)
    with (tmp_path/'console.log').open('w') as log:
        process = subprocess.Popen([sys.executable, '-m', 'gr00t.rl.auto_open.persistent', 'client', '--', *cmd],
                                 env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic()+15
            while not list((tmp_path/'workers').glob('*/ready')):
                assert process.poll() is None, (tmp_path/'console.log').read_text()
                assert time.monotonic() < deadline
                time.sleep(.02)
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=15) == 130, (tmp_path/'console.log').read_text()
            root = next((tmp_path/'workers').glob('*/ready')).parent
            assert EpisodeReader(root/'shard').manifest['outcome']['execution_status'] == 'aborted'
            assert not list(root.glob('*.lease'))
            assert (root/'STOP').exists()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            for path in (tmp_path/'workers').glob('*/worker.json'):
                metadata = json.loads(path.read_text())
                if alive(metadata):
                    os.killpg(metadata['pid'], signal.SIGKILL)
