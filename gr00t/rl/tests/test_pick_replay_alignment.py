"""Pick adapter must check source coordinates independently of written targets."""
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.data_collection.replay_alignment import replay_scene_translation
from gr00t.rl.pick.replay import replay_frame_batch, verify_replayed_scene


def pick_state():
    root = torch.zeros(1, 13)
    root[:, :3] = torch.tensor([1040.1, 640.2, 2.5])
    root[:, 3] = 1
    obj = root.clone()
    obj[:, 2] += .2
    ee = obj[:, :3].clone()
    pre = dict(root_states=root, object_state=obj, ee_pos=ee,
               dof_pos=torch.zeros(1, 19), dof_vel=torch.zeros(1, 19),
               distractor_states=obj[:, None].clone())
    record = dict(pre=pre)
    delta = torch.as_tensor(replay_scene_translation(
        {'batch_scene_origin_m': [1040, 640, 2]}, [0, 80, 5]))[None]
    batch = replay_frame_batch([record], [1], 0, [{'distractors': [{}]}],
                               torch.zeros(1, 1, 13), delta)
    def actor(state):
        return SimpleNamespace(data=SimpleNamespace(root_state_w=state))
    env = SimpleNamespace(robot=actor(batch['root_states'][0].clone()),
                          robot_basket=actor(batch['root_states'][0].clone()),
                          pick_object=actor(batch['object_state'][0].clone()),
                          pick_distractors=[actor(batch['distractor_states'][0, :, 0].clone())])
    env.robot.body_names = ['gripper_link']
    env.robot.data.body_pos_w = (ee.double() + delta).float()[:, None]
    return env, record, batch


def test_pick_adapter_checks_robot_ee_object_basket_and_distractor_against_original():
    env, record, _ = pick_state()
    assert verify_replayed_scene(env, record, 0, 0, [1040, 640, 2], [0, 80, 5], 1) < 1e-5
    assert record['pre']['root_states'][0, 0] > 1000  # Source remains untouched.


@pytest.mark.parametrize('actor', ['robot', 'robot_basket', 'pick_object', 'distractor', 'ee'])
def test_pick_adapter_rejects_wrong_restored_position(actor):
    env, record, batch = pick_state()
    if actor == 'ee':
        env.robot.data.body_pos_w[0, 0, 0] += .001
    else:
        obj = env.pick_distractors[0] if actor == 'distractor' else getattr(env, actor)
        obj.data.root_state_w[0, 0] += .001
    with pytest.raises(RuntimeError, match='scene-relative position mismatch'):
        verify_replayed_scene(env, record, 0, 0, [1040, 640, 2], [0, 80, 5], 1)


def test_matching_wrong_write_target_cannot_hide_reset_reanchoring():
    env, record, batch = pick_state()
    # Even if the SDK exactly matches a wrong command, original scene positions win.
    batch['root_states'][0, 0, 0] += 1.448
    env.robot.data.root_state_w.copy_(batch['root_states'][0])
    with pytest.raises(RuntimeError, match='scene-relative position mismatch'):
        verify_replayed_scene(env, record, 0, 0, [1040, 640, 2], [0, 80, 5], 1)
