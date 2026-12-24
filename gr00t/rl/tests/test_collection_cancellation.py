"""Manual cancellation drains the existing publication path across tasks."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gr00t.rl.data_collection.cancellation import collection_stop_signals
from gr00t.rl.data_collection.episode import EpisodeData, EpisodeReader
from gr00t.rl.data_collection.terminal_writer import TerminalEpisodeWriter


@pytest.mark.parametrize('signum', [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_stop_latches_once_and_restores_signal_handlers(signum):
    original = signal.getsignal(signum)
    with collection_stop_signals() as stop:
        os.kill(os.getpid(), signum)
        first = stop.details.copy()
        os.kill(os.getpid(), signum)
        assert stop.details == first
        assert stop.details['signal'] == signum
    assert signal.getsignal(signum) == original


@pytest.mark.parametrize('already_requested', [False, True])
def test_rearm_after_kit_overrides_sigterm_preserves_pending_stop(already_requested):
    with collection_stop_signals() as stop:
        if already_requested:
            stop.request('before_kit')
        # Isaac Lab AppLauncher replaces SIGTERM with an immediate abort callback.
        def kit_abort(*args):
            pytest.fail('Kit abort callback bypassed terminal publication')
        signal.signal(signal.SIGTERM, kit_abort)
        stop.install_signal_handlers()
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop.requested
        assert stop.details['source'] == ('before_kit' if already_requested else 'signal')


def captured_episode(seed, task='door_open', scene='manual', frames=3):
    return EpisodeData(episode_index=0, seed=seed,
        observation_state=np.zeros((frames, 58), dtype=np.float32),
        action=np.arange(frames*25, dtype=np.float32).reshape(frames, 25)*.0001,
        task=dict(kind=task), outcome=dict(execution_status='finished', terminal_success=True),
        provenance=dict(images_enabled=False, camera_mode='none', scene_provider=scene),
        raw_audit=dict(frame_index=np.arange(frames), sim_time_ns=np.arange(frames)*20_000_000,
                       task_stage=np.full(frames, 'APPROACH')))


@pytest.mark.parametrize('task', ['door_open', 'pick_external', 'pick_basket', 'place_external'])
@pytest.mark.parametrize('scene', ['doorman', 'manual', 'vlnverse'])
@pytest.mark.parametrize('frames', [0, 3])
def test_manual_abort_uses_existing_writer_and_never_rewrites_finished_peer(tmp_path, task, scene, frames):
    writer = TerminalEpisodeWriter(tmp_path/'logs')
    first = tmp_path/'shards/episode-seed1000'
    second = tmp_path/'shards/episode-seed1001'
    kwargs = dict(simulation_provenance=dict(camera_mode='none'))
    writer.submit(1000, captured_episode(1000, task, scene), dataset_dir=first, writer_kwargs=kwargs)
    writer.pending[1000].result()
    hashes = {str(p.relative_to(first)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in first.rglob('*') if p.is_file()}
    data = captured_episode(1001, task, scene, frames=frames)
    with collection_stop_signals() as stop:
        os.kill(os.getpid(), signal.SIGTERM)
        writer.submit(1001, data, dataset_dir=second, writer_kwargs=kwargs,
            interruption=stop.episode('APPROACH', frames), summary_path=tmp_path/'summary.json',
            summary=dict(success=False, failure='max_steps'))
        writer.close()
    assert hashes == {str(p.relative_to(first)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in first.rglob('*') if p.is_file()}
    reader = EpisodeReader(second)
    assert reader.manifest['status'] == 'complete'
    assert reader.manifest['frames'] == frames
    assert reader.manifest['outcome']['execution_status'] == 'aborted'
    assert reader.manifest['outcome']['termination_reason'] == 'manual_abort'
    assert reader.manifest['outcome']['terminal_success'] is None
    assert reader.manifest['outcome']['failure_reason'] is None
    assert not reader.manifest['acceptance']['accepted']
    assert 'manual_abort' in reader.manifest['acceptance']['reasons']
    with np.load(second/reader.manifest['files']['execution']) as saved:
        np.testing.assert_array_equal(saved['action'], data.action)
    report = json.loads((second/'meta/acceptance_report.json').read_text())
    assert report['manual_aborted_episodes'] == 1 and report['completed_episodes'] == 0
    assert json.loads((tmp_path/'summary.json').read_text())['success'] is None


@pytest.mark.parametrize('point', ['before', 'physics', 'after'])
def test_stop_finishes_current_capture_pair_without_another_physics_step(point):
    from gr00t.rl.task_runtime import BatchedTaskLoop
    from gr00t.rl.tests.test_task_runtime import runner
    policy, calls = runner(1)
    initial = dict(value=0)
    stage = torch.ones(1, dtype=torch.long)
    captures, planned = [], []
    with collection_stop_signals() as stop:
        def step():
            if point == 'physics':
                stop.request('test')
            return dict(low_level_action=torch.zeros(1, 18), state=dict(value=1))
        policy.step_once = step
        def before(*args):
            captures.append('before')
            if point == 'before':
                stop.request('test')
        def after(*args):
            captures.append('after')
            if point == 'after':
                stop.request('test')
        fsm = SimpleNamespace(stage=stage, command=lambda *args: None, advance=lambda *args: {})
        planner = SimpleNamespace(plan_events=lambda *args: planned.append(True))
        loop = BatchedTaskLoop(policy, [1000], max_steps=10, success_stage=9, failure_stage=10)
        timing = dict.fromkeys(('command_s', 'teleop_prepare_s', 'policy_physics_s', 'advance_s', 'planning_s'), 0.)
        frames = list(loop.run_stages(fsm, planner, initial,
            SimpleNamespace(flush=lambda env: None), timing=timing,
            capture_before=before, capture_after=after))
    assert captures == ['before', 'after']
    assert loop.physics_steps == 1 and loop.step_counts.tolist() == [1]
    assert frames[-1][1]['value'] == 1
    assert not planned


@pytest.mark.parametrize('resource', ['camera', 'model'])
@pytest.mark.parametrize('manual_stop', [False, True])
def test_cleanup_failure_allows_existing_writer_to_publish_before_error(
        tmp_path, resource, manual_stop):
    from gr00t.rl.task_runtime import BatchedTaskLoop
    from gr00t.rl.tests.test_task_runtime import runner
    policy, calls = runner(1)
    policy.step_once = lambda: dict(low_level_action=torch.zeros(1,18),state=dict(value=1))
    closed=[]
    def close(name):
        if name=='camera' and loop.physics_steps==0:return
        closed.append(name)
        if name==resource:raise RuntimeError(name+' release failed')
    policy.rgb_camera_manager=SimpleNamespace(end_shared_capture=lambda:close('camera'))
    dagger=SimpleNamespace(use_model=lambda *args:False,command_expert=lambda *args:False,
        record=lambda *args:None,close=lambda:close('model'))
    fsm=SimpleNamespace(stage=torch.ones(1,dtype=torch.long),
        command=lambda *args:None,advance=lambda *args:{})
    planner=SimpleNamespace(plan_events=lambda *args:None)
    timing=dict.fromkeys(('command_s','teleop_prepare_s','policy_physics_s','advance_s','planning_s'),0.)
    loop=BatchedTaskLoop(policy,[1000],max_steps=1,success_stage=9,failure_stage=10)
    shard=tmp_path/'shards/episode-seed1000'
    with collection_stop_signals() as stop:
        def after(*args):
            if manual_stop:stop.request('test')
        result=list(loop.run_stages(fsm,planner,dict(value=0),
            SimpleNamespace(flush=lambda env:None),timing=timing,dagger=dagger,
            capture_after=after,defer_cleanup_errors=True))
        assert len(result)==loop.physics_steps==1 and closed==['camera','model']
        writer=TerminalEpisodeWriter(tmp_path/'logs')
        data=captured_episode(1000,frames=loop.physics_steps)
        writer.submit(1000,data,dataset_dir=shard,
            writer_kwargs=dict(simulation_provenance=dict(camera_mode='none')),
            interruption=stop.episode('APPROACH',1) if manual_stop else None)
        writer.close()
        reader=EpisodeReader(shard)
        assert reader.manifest['frames']==1
        assert reader.manifest['outcome']['execution_status']==('aborted' if manual_stop else 'finished')
        np.testing.assert_array_equal(reader.execution()['action'],data.action)
        with pytest.raises(RuntimeError,match=resource+' release failed'):
            loop.raise_cleanup_errors()


def test_cleanup_failure_is_not_silenced_without_a_publication_owner():
    from gr00t.rl.task_runtime import BatchedTaskLoop
    from gr00t.rl.tests.test_task_runtime import runner
    policy,_=runner(1)
    def fail():raise RuntimeError('model release failed')
    dagger=SimpleNamespace(close=fail)
    loop=BatchedTaskLoop(policy,[1000],max_steps=1,success_stage=9,failure_stage=10)
    fsm=SimpleNamespace(stage=torch.full((1,),9,dtype=torch.long))
    with pytest.raises(RuntimeError,match='model release failed'):
        list(loop.run_stages(fsm,None,None,None,timing={},dagger=dagger))


def test_supervisor_waits_for_real_abort_publication_and_aggregates_shards(tmp_path):
    script = tmp_path/'rank.py'
    script.write_text('''import argparse,sys,time
from pathlib import Path
from gr00t.rl.data_collection.cancellation import collection_stop_signals
from gr00t.rl.data_collection.terminal_writer import TerminalEpisodeWriter
from gr00t.rl.tests.test_collection_cancellation import captured_episode
p=argparse.ArgumentParser();p.add_argument('--output_dir');args,_=p.parse_known_args()
root=Path(args.output_dir)
with collection_stop_signals() as stop:
 writer=TerminalEpisodeWriter(root/'logs/rank0-control')
 kw=dict(simulation_provenance=dict(camera_mode='none'))
 writer.submit(1000,captured_episode(1000),dataset_dir=root/'shards/episode-seed1000',writer_kwargs=kw)
 writer.pending[1000].result()
 (root/'ready').touch()
 while not stop.requested:time.sleep(.02)
 time.sleep(.2)
 writer.submit(1001,captured_episode(1001),dataset_dir=root/'shards/episode-seed1001',writer_kwargs=kw,interruption=stop.episode('GRASP',3))
 writer.close()
 (root/'logs/rank0-control/summary.json').write_text('{}')
sys.exit(130)
''')
    root = tmp_path/'collection'
    env = dict(os.environ, COLLECTION_SHUTDOWN_GRACE_S='3')
    for name in ('AUTO_OPEN_LAUNCH_LEASE', 'AUTO_OPEN_MANAGED_RANK_PARENT_PID', 'AUTO_OPEN_PERSISTENT_WORKER_ROOT'):
        env.pop(name, None)
    with (tmp_path/'console.log').open('w') as log:
        process = subprocess.Popen([sys.executable, '-m', 'gr00t.rl.batch_workflow',
            '--root', str(root), '--entry', str(script), '--gpu-ids', '0', '--seeds', '1000', '1001'],
            env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic()+15
            while not (root/'ready').exists():
                assert process.poll() is None, (tmp_path/'console.log').read_text()
                assert time.monotonic() < deadline
                time.sleep(.02)
            first = root/'shards/episode-seed1000/episodes/episode_000000/manifest.json'
            original = first.read_bytes()
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=15) == 130, (tmp_path/'console.log').read_text()
            assert first.read_bytes() == original
            assert EpisodeReader(root/'shards/episode-seed1001').manifest['outcome']['execution_status'] == 'aborted'
            report = json.loads((root/'acceptance_report.json').read_text())
            assert report['total_episodes'] == 2 and report['manual_aborted_episodes'] == 1
            interruption = json.loads((root/'interruption.json').read_text())
            assert interruption['finalized_seeds'] == [1000, 1001]
            assert interruption['unfinalized_seeds'] == interruption['forced_rank_pids'] == []
            assert not (root/'runtime_error.json').exists()
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
