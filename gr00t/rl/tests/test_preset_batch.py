"""GPU batch parity against the pinned upstream CPU oracle (tests only)."""

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from gr00t.rl.robot_control.preset_batch import plan_preset_batch
from gr00t.rl.utils.b2z1_asset import ROBOT_RESOURCES


@lru_cache(maxsize=1)
def deployment_preset_planner():
    from legged_gym.utils.preset_planner import PresetPlanner
    return PresetPlanner(ROBOT_RESOURCES / "urdf/b2z1_refined_gripper_collision.urdf",
                         speed=1.6, acceleration=4., payload_radius=.1)
from gr00t.rl.robot_control.precision import published_tensor
from gr00t.rl.pick.task_config import FRONT_PRESET, MIDDLE_PRESET, BACK_PRESET


def inputs(start, device="cuda"):
    start = torch.as_tensor(np.array(start), dtype=torch.float64, device=device)
    root = start.new_zeros(len(start), 13)
    root[:, 2], root[:, 3] = .55, 1
    root[:, 0] = torch.arange(len(start), device=device) * 3.
    return dict(root_states=root, arm_joint_positions=start)


def limits(state):
    g = deployment_preset_planner().geometry
    return state['arm_joint_positions'].new_tensor(np.stack((g.lower, g.upper), -1))


def test_imported_algorithm_and_collision_inputs_are_byte_identical_to_upstream():
    root = Path(__file__).resolve().parents[1] / 'third_party/visual_wholebody_lowlevel'
    manifest = json.loads((root / 'preset_planner_provenance.json').read_text())
    assert manifest['commit'] == '37f05e7682f6adaca3a9c4b36ee25837364eec07'
    for relative, digest in manifest['sha256'].items():
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == digest, relative


@pytest.mark.parametrize('device', ['cuda'])
def test_50_environment_batch_matches_independent_single_plans_at_playback_times(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    planner = deployment_preset_planner()
    presets = np.array([FRONT_PRESET, MIDDLE_PRESET, BACK_PRESET])
    pairs = np.array([(a,b) for a in range(3) for b in range(3) if a != b])
    owner = np.arange(50) % len(pairs)
    start = presets[pairs[owner, 0]].copy()
    start[6:] += np.random.default_rng(15).uniform(-.08, .08, (44, 6))
    goal = presets[pairs[owner, 1]]
    state = inputs(start, device)
    before = {k: v.clone() for k,v in state.items()}
    aperture = torch.linspace(0, math.pi/3, 50, device=device, dtype=torch.float64)
    commands, path, valid, report = plan_preset_batch(
        state, state['arm_joint_positions'].new_tensor(goal), limits(state), .02,
        aperture=aperture, capacity=512)
    assert valid.all()
    assert commands.device.type == path[0].device.type == device
    for row in range(50):
        single = planner.plan(start[row], goal[row], gripper=-float(aperture[row]))
        expected = published_tensor(torch.as_tensor(single.sample(np.arange(512)*.02), device=device))
        torch.testing.assert_close(commands[row], expected, rtol=1e-6, atol=2e-7)
        assert path[2][row] == math.ceil(single.duration/.02)+1
        assert float(report['duration_s'][row]) == pytest.approx(single.duration, abs=1e-12)
        assert report['preset_status'][row] == {'clear':0,'escape':1,'best_effort':2}[single.status]
        assert report['max_speed_rad_s'][row] <= 1.6+1e-10
        assert report['max_acceleration_rad_s2'][row] <= 4.+1e-10
        assert report['recontact_after_release'][row] == single.recontact_after_release
    for key in state:
        torch.testing.assert_close(state[key], before[key], rtol=0, atol=0)


def test_best_effort_is_executed_and_invalid_rows_are_isolated_without_clipping():
    collision = [.572399,2.218688,-.631546,-.644256,.519382,2.379639]
    state = inputs([FRONT_PRESET, collision, FRONT_PRESET, FRONT_PRESET])
    state['arm_joint_positions'][2, 0] = 99.
    goal = state['arm_joint_positions'].new_tensor([collision, FRONT_PRESET, BACK_PRESET, BACK_PRESET])
    commands, path, valid, report = plan_preset_batch(
        state, goal, limits(state), .02, aperture=torch.zeros(4,device='cuda'), capacity=1024)
    assert valid.tolist() == [True, True, False, True]
    assert report['preset_status'][0] == 2
    assert report['best_effort'][0]
    assert report['preset_status'][2] == -1
    for row in (0,1,3):
        torch.testing.assert_close(commands[row, path[2][row]-1], published_tensor(goal[row]), rtol=0, atol=0)
    assert commands[2,0,0] == 99.  # rejected, never clipped into a different request


def test_capacity_rejection_does_not_compress_or_truncate_an_executed_trajectory():
    state = inputs([FRONT_PRESET, FRONT_PRESET])
    goal = state['arm_joint_positions'].new_tensor([BACK_PRESET, FRONT_PRESET])
    _, path, valid, report = plan_preset_batch(
        state, goal, limits(state), .02, aperture=torch.zeros(2,device='cuda'), capacity=20)
    assert valid.tolist() == [False, True]
    assert report['trajectory_capacity_exceeded'].tolist() == [True, False]
    assert report['duration_s'][0] > (20-1)*.02
    assert path[2][0] == 1


def test_collection_entry_uses_same_path_regardless_of_legacy_scene_and_payload_vetoes():
    from gr00t.rl.pick.transfer import plan_preset_batch as collection_plan

    class Forbidden:
        def __getattr__(self, name):
            raise AssertionError('legacy scene search must not run: '+name)

    state = inputs([MIDDLE_PRESET])
    goal = state['arm_joint_positions'].new_tensor([BACK_PRESET])
    expected, _, _, _ = plan_preset_batch(
        state, goal, limits(state), .02, aperture=torch.zeros(1,device='cuda'), capacity=512)
    for carrying in (False, True):
        actual, _, valid, _ = collection_plan(
            state, goal, limits(state), Forbidden(), Forbidden(), .02,
            points=torch.zeros(1,1,3), mask=torch.ones(1,1,dtype=torch.bool),
            aperture=torch.zeros(1,device='cuda'), carrying=carrying, capacity=512,
            allow_goal_adjustment=True)
        assert valid.all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_empty_batch_has_correct_shapes():
    state = inputs(np.empty((0,6)))
    commands, path, valid, _ = plan_preset_batch(
        state, state['arm_joint_positions'], limits(state), .02,
        aperture=torch.empty(0,device='cuda'), capacity=8)
    assert commands.shape == (0,8,6)
    assert path[0].shape == (0,8,3)
    assert path[1].shape == (0,8,4)
    assert valid.shape == path[2].shape == (0,)


def test_cpu_fallback_is_forbidden():
    state = inputs([MIDDLE_PRESET], device='cpu')
    with pytest.raises(ValueError, match='CPU fallback is disabled'):
        plan_preset_batch(state, state['arm_joint_positions'], limits(state), .02,
                          aperture=torch.zeros(1), capacity=8)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA simulator required')
def test_gpu_preset_backend_initializes_after_kit_startup(isaacsim_imports):
    # Kit can select its bundled Warp instead of the standalone pip package.
    # Importing the wrapper alone does not exercise its lazy compiler import.
    isaacsim_imports(['gr00t.rl.robot_control.preset_cuda.runtime'],probe='''
import os,torch
from gr00t.rl.robot_control.preset_cuda.runtime import preset_cuda
gpu=int(os.environ.get("ISAACSIM_TEST_GPU","0"))
torch.cuda.set_device(gpu)
preset_cuda(torch.device("cuda:"+str(gpu)))
from gr00t.rl.tests.test_preset_batch import (
    test_50_environment_batch_matches_independent_single_plans_at_playback_times,
    test_gpu_lbfgsb_matches_cpu_oracle_for_collision_goals_and_budget_exhaustion,
)
test_50_environment_batch_matches_independent_single_plans_at_playback_times('cuda')
test_gpu_lbfgsb_matches_cpu_oracle_for_collision_goals_and_budget_exhaustion()
torch.cuda.synchronize(gpu)
app.update()
''')


def test_gpu_constants_reproduce_upstream_geometry_and_candidate_bank():
    from gr00t.rl.robot_control.preset_cuda.export_geometry import export
    from gr00t.rl.robot_control.preset_cuda import runtime

    assert json.loads(Path(runtime.__file__).with_name('geometry.json').read_text()) == export()


def test_runtime_forbids_state_downloads_and_is_independent_of_batch_order(monkeypatch):
    state = inputs([FRONT_PRESET,MIDDLE_PRESET,BACK_PRESET,FRONT_PRESET])
    goal = state['arm_joint_positions'].roll(1,0).contiguous()
    aperture = goal.new_zeros(4)
    bound = limits(state)
    expected = plan_preset_batch(state,goal,bound,.02,aperture=aperture,capacity=512)
    order = torch.tensor([3,1,0,2],device=goal.device)
    local = {k:v[order] for k,v in state.items()}

    def forbidden(*args,**kwargs):
        raise AssertionError('runtime attempted to download GPU data')

    with monkeypatch.context() as patch:
        for name in ('cpu','numpy','item','tolist','__bool__'):
            patch.setattr(torch.Tensor,name,forbidden)
        result = plan_preset_batch(local,goal[order],bound,.02,aperture=aperture,capacity=512)
    torch.testing.assert_close(result[0],expected[0][order],rtol=0,atol=0)
    torch.testing.assert_close(result[1][2],expected[1][2][order],rtol=0,atol=0)


def test_gpu_lbfgsb_matches_cpu_oracle_for_collision_goals_and_budget_exhaustion():
    from gr00t.rl.robot_control.preset_cuda.runtime import preset_cuda

    oracle = deployment_preset_planner()
    rng = np.random.default_rng(39)
    start = rng.uniform(oracle.geometry.lower,oracle.geometry.upper,(24,6))
    goal = rng.uniform(oracle.geometry.lower,oracle.geometry.upper,(24,6))
    goal[:8] = [.572399,2.218688,-.631546,-.644256,.519382,2.379639]
    gripper = rng.uniform(-np.pi/3,0,24)
    state = inputs(start)
    device = state['arm_joint_positions'].device
    backend = preset_cuda(device)
    with torch.cuda.device(device):
        result = backend.plan(state['arm_joint_positions'],torch.tensor(goal,device=device),
                              torch.tensor(gripper,device=device),.02,2048)
    assert (result[5][:,9]>0).any()
    assert (result[5][:,9]<=8).all()
    for row in range(24):
        expected = oracle.plan(start[row],goal[row],gripper=gripper[row])
        torch.testing.assert_close(result[6][row],torch.tensor(expected.spline.c,device=device),
                                   rtol=1e-7,atol=1e-8)
        assert float(result[5][row,0]) == pytest.approx(expected.duration,abs=1e-7)
        assert result[4][row] == {'clear':0,'escape':1,'best_effort':2}[expected.status]


@pytest.mark.skipif(torch.cuda.device_count()<2, reason='Second CUDA device unavailable')
def test_second_gpu_and_nondefault_stream_use_the_correct_context():
    device = torch.device('cuda:1')
    state = inputs([MIDDLE_PRESET,BACK_PRESET],device=device)
    bound = limits(state)
    goal = state['arm_joint_positions'].flip(0).contiguous()
    aperture = goal.new_zeros(2)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        result = plan_preset_batch(state,goal,bound,.02,aperture=aperture,capacity=512)
    torch.cuda.current_stream(device).wait_stream(stream)
    assert result[0].device == device
    assert result[2].all()
    torch.testing.assert_close(result[0][:,-1],published_tensor(goal),rtol=0,atol=0)
