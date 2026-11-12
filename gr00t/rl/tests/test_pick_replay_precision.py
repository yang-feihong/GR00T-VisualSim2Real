from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.pick.replay import state_restore_validation


def state():
    rigid = torch.zeros(1, 13)
    rigid[:, 3] = 1
    joints = torch.zeros(1, 19)
    env = SimpleNamespace(
        robot=SimpleNamespace(data=SimpleNamespace(root_state_w=rigid.clone(),
                                                   joint_pos=joints.clone(), joint_vel=joints.clone())),
        pick_object=SimpleNamespace(data=SimpleNamespace(root_state_w=rigid.clone())),
        pick_distractors=[],
    )
    pre = dict(root_states=rigid[None].clone(), object_state=rigid[None].clone(),
               dof_pos=joints[None].clone(), dof_vel=joints[None].clone())
    return env, pre


@pytest.mark.parametrize("position,direction", [(512.0, -float("inf")),
    (634.4775390625, float("inf")), (-512.0, -float("inf"))])
def test_adjacent_world_position_is_accepted_and_raw_error_is_retained(position, direction):
    env, pre = state()
    expected = torch.tensor(position, dtype=torch.float32)
    pre['root_states'][0, 0, 0] = expected
    env.robot.data.root_state_w[0, 0] = torch.nextafter(expected, torch.tensor(direction))
    result = state_restore_validation(env, pre, 0)
    assert result['valid']
    assert result['absolute_error'] > 1e-5
    assert state_restore_validation(env, pre, 0)["absolute_error"] == result['absolute_error']


def test_millimeter_translation_at_large_coordinates_is_rejected():
    env, pre = state()
    pre['object_state'][0, 0, 0] = 634.4775390625
    env.pick_object.data.root_state_w[0, 0] = 634.4785390625
    assert not state_restore_validation(env, pre, 0)['valid']


@pytest.mark.parametrize("field", ['joint_pos', 'joint_vel', 'orientation', 'linear_velocity'])
def test_non_position_errors_keep_absolute_tolerance(field):
    env, pre = state()
    if field in ['joint_pos','joint_vel']:
        getattr(env.robot.data, field)[0, 0] = 2e-5
    else:
        env.robot.data.root_state_w[0, 4 if field == 'orientation' else 7] = 2e-5
    assert not state_restore_validation(env, pre, 0)['valid']


def test_quaternion_sign_equivalence_and_nonfinite_rejection():
    env, pre = state()
    env.robot.data.root_state_w[:, 3:7] *= -1
    assert state_restore_validation(env, pre, 0)['valid']
    env.robot.data.root_state_w[:, 0] = float('nan')
    assert not state_restore_validation(env, pre, 0)['valid']
