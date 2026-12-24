"""Earlier episodes keep their own terminal geometry as the batch continues."""
from types import SimpleNamespace
import ast
import json
from pathlib import Path

import pytest
import torch

from gr00t.rl.auto_open.dagger_terminal import DaggerTerminalSnapshot


def geometry(n):
    return SimpleNamespace(num_envs=n, device='cpu',
        env=SimpleNamespace(arm_joint_ids=torch.arange(6)),middle_arm_joint_target=torch.zeros(n,6),
        _tail_clearance=lambda state, rows:state['clearance'][rows],
        _doorway_open=lambda state, rows:state['opened'][rows])


def test_fifty_different_end_times_ignore_later_inactive_robot_and_door_drift():
    n=50;fsm=geometry(n)
    state=dict(clearance=torch.full((n,),-1.),opened=torch.zeros(n,dtype=torch.bool))
    state["dof_pos"]=torch.zeros(fsm.num_envs,6)
    terminal=DaggerTerminalSnapshot(fsm,state)
    for frame in range(1,n+1):
        active=torch.arange(n)>=frame-1
        state['clearance'].fill_(-99.)
        state['clearance'][active]=frame*.01
        state['opened'][:]=active
        state['dof_pos'].fill_(99.)
        state['dof_pos'][active]=frame*.001
        terminal.observe(fsm,state,active,frame)
    torch.testing.assert_close(terminal.clearance,torch.arange(1,n+1)*.01)
    assert terminal.opened.all()
    torch.testing.assert_close(terminal.middle_error,torch.arange(1,n+1)*.001)
    assert terminal.state_frame.tolist()==list(range(1,n+1))
    assert (state['clearance'][:-1]<0).all()


def test_zero_action_rows_keep_the_initial_observation():
    fsm=geometry(2)
    state=dict(clearance=torch.tensor([.2,-1.]),opened=torch.tensor([True,False]))
    state["dof_pos"]=torch.zeros(fsm.num_envs,6)
    terminal=DaggerTerminalSnapshot(fsm,state)
    state['clearance'][:]=torch.tensor([-5.,.1]);state['opened'][:]=False
    state["dof_pos"][:]=torch.tensor([[.9]*6,[.01]*6])
    terminal.observe(fsm,state,torch.tensor([False,True]),8)
    torch.testing.assert_close(terminal.middle_error,torch.tensor([0.,.01]))
    torch.testing.assert_close(terminal.clearance,torch.tensor([.2,.1]))
    assert terminal.opened.tolist()==[True,False]
    assert terminal.state_frame.tolist()==[0,8]


@pytest.mark.parametrize('stage,frames', [
    ('INITIALIZATION', 0), ('APPROACH_HANDLE', 3), ('PUSH_PANEL_OPEN', 3),
    ('PASS_THROUGH_DOORWAY', 3),
])
def test_dagger_failure_publishes_before_peer_finishes_even_without_a_model_log(tmp_path, stage, frames):
    from gr00t.rl.data_collection.episode import EpisodeReader
    from gr00t.rl.data_collection.terminal_writer import TerminalEpisodeWriter
    from gr00t.rl.data_collection.door_acceptance import evaluate_door_episode
    from gr00t.rl.tests.test_collection_cancellation import captured_episode

    # Execute the runtime's terminal DAgger materialization without importing Kit.
    tree = ast.parse((Path(__file__).parents[1]/'auto_open/runtime.py').read_text())
    publisher = next(node for node in ast.walk(tree)
                     if isinstance(node, ast.FunctionDef) and node.name == 'publish_completed')
    materializer = next(node for node in publisher.body if isinstance(node, ast.If)
                        and any(isinstance(child, ast.Attribute) and child.attr == 'dagger_diagnostics'
                                for child in ast.walk(node)))
    fsm = geometry(2)
    state = dict(clearance=torch.tensor([-1., -2.]), opened=torch.tensor([False, False]),
                 dof_pos=torch.zeros(2, 6))
    terminal = DaggerTerminalSnapshot(fsm, state)
    output = tmp_path/'logs'
    output.mkdir()
    records = [dict(event='control', step=step, active=[True, True], source=[1, 0])
               for step in range(frames)]
    if frames:
        (output/'dagger_control.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
        terminal.observe(fsm, state, torch.tensor([True, True]), frames)
    controllers = [SimpleNamespace(), SimpleNamespace()]
    scope = dict(args=SimpleNamespace(dagger=True, output_dir=output), Path=Path, json=json,
                 dagger_terminal=terminal, controllers=controllers, rows=[0],
                 stop_request=SimpleNamespace(requested=False))
    exec(compile(ast.Module(body=[materializer], type_ignores=[]), '<terminal-materialization>', 'exec'), scope)
    assert not hasattr(controllers[1], 'dagger_diagnostics')

    episode = captured_episode(1000, frames=frames)
    episode.raw_audit['task_stage'] = [stage]*frames
    episode.outcome.update(terminal_success=False, task_success=False,
                           failure_stage=stage, failure_reason='test_failure')
    episode.acceptance_reasons = ('autoopen_failure:'+stage,)
    episode.diagnostics['dagger'] = controllers[0].dagger_diagnostics
    shard = tmp_path/'shards/episode-seed1000'
    writer = TerminalEpisodeWriter(output)
    try:
        writer.submit(1000, episode, dataset_dir=shard, writer_kwargs=dict(
            acceptance=evaluate_door_episode,
            simulation_provenance=dict(camera_mode='none')))
        # The other row is still active; batch close has not run.
        writer.pending[1000].result(timeout=10)
        reader = EpisodeReader(shard)
        assert reader.manifest['status'] == 'complete'
        assert reader.manifest['frames'] == frames
        assert reader.manifest['outcome']['failure_stage'] == stage
        assert not reader.manifest['acceptance']['accepted']
        assert 'task_incomplete' in reader.manifest['acceptance']['reasons']
        assert not (tmp_path/'shards/episode-seed1001').exists()
        diagnostics = json.loads((reader.directory/'diagnostics.json').read_text())
        assert diagnostics['dagger']['control_sources'] == ['model']*frames
    finally:
        writer.close()
