"""Regression coverage for raw command A versus joint-target FK command B."""
from collections import defaultdict

import numpy as np
import pytest
import torch

from gr00t.rl.data_collection.ee_commands import (
    ACTION_SEMANTICS_VERSION, LEGACY_ACTION_SEMANTICS_VERSION,
    action_audit_reasons, action_semantics_metadata, command_height_invariant_poses,
)
from gr00t.rl.data_collection.schema import height_invariant_pose, quaternion_wxyz_to_matrix, dataset_tool_rotation
from gr00t.rl.data_collection.auto_open_collector import AutoOpenStandardEpisodeCollector


@pytest.mark.parametrize('mode', ['physical', 'legacy'])
def test_raw_pose_conversion_matches_scalar_reference_without_fk(mode):
    roots = torch.zeros(2, 13)
    roots[:, :3] = torch.tensor([[32., -64., .52], [-128., 96., .4]])
    roots[:, 3:7] = torch.tensor([[.9, .1, .2, .3], [.7, -.2, .3, -.1]])
    roots[:, 3:7] /= roots[:, 3:7].norm(dim=-1, keepdim=True)
    positions = roots[:, :3] + torch.tensor([[.4, .2, .3], [.6, -.1, .5]])
    quats = torch.tensor([[.8, -.2, .4, .1], [.6, .3, -.1, .2]])
    quats /= quats.norm(dim=-1, keepdim=True)
    actual = command_height_invariant_poses(roots, positions, quats, ee_recording_mode=mode)
    for i in range(2):
        expected = height_invariant_pose(
            roots[i, :3].numpy(), roots[i, 3:7].numpy(), positions[i].numpy(),
            dataset_tool_rotation(quaternion_wxyz_to_matrix(quats[i].numpy()), ee_recording_mode=mode),
        )
        np.testing.assert_allclose(actual[i], expected, rtol=0, atol=1e-6)
        singleton = command_height_invariant_poses(roots[i:i+1], positions[i:i+1], quats[i:i+1], ee_recording_mode=mode)
        torch.testing.assert_close(actual[i], singleton[0], rtol=0, atol=0)


@pytest.mark.parametrize('joint_mode', [False, True])
def test_door_records_current_raw_goal_and_keeps_b_independent(joint_mode):
    collector = AutoOpenStandardEpisodeCollector.__new__(AutoOpenStandardEpisodeCollector)
    root = np.array([2., 3., .5, 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.], dtype=np.float32)
    collector._pending = {'snapshot': {'root': root}, 'high': np.zeros(10), 'frame_index': 0, 'sim_time_ns': 0, 'stage_name': 'GRASP_HANDLE'}
    collector.ee_recording_mode = 'physical'
    collector.actions = []
    collector.audit = defaultdict(list)
    collector.timing = defaultdict(float)
    collector._mode_flags = lambda *a, **kw: (joint_mode, False)
    collector._record_events = lambda state: None
    collector._append_post_state_audit = lambda *args: None
    b = np.array([1., 0., 0., 0., 1., 0., .1, .2, .3], dtype=np.float32)
    post = {
        'root_states': root[None],
        'arm_position_target': np.zeros((1, 6)), 'arm_raw_position_target': np.zeros((1, 6)),
        'base_command': np.zeros((1, 3)), 'gripper_command': np.zeros((1, 1)),
        'gripper_actuator_target': np.zeros((1, 1)),
        'ee_goal_cart_world': np.array([[2.8, 3.1, 1.2]], dtype=np.float32),
        'ee_goal_orn_quat_world': np.array([[0., 1., 0., 0.]], dtype=np.float32),
    }
    collector.complete_after_step({'state': post}, contacts=[], target_height_invariant_pose=b)
    action = collector.actions[0]
    expected = height_invariant_pose(root[:3], root[3:7], post['ee_goal_cart_world'][0], quaternion_wxyz_to_matrix(post['ee_goal_orn_quat_world'][0]))
    np.testing.assert_allclose(action[5:14], expected, atol=1e-6)
    np.testing.assert_array_equal(action[16:25], b)
    assert not np.array_equal(action[5:14], action[16:25])
    np.testing.assert_array_equal(collector.audit['ee_goal_orn_quat_world'][0], post['ee_goal_orn_quat_world'][0])
    assert collector.audit['arm_cartesian_command_active'] == [not joint_mode]


def _new_pick_record():
    from gr00t.rl.tests.test_pick_collection import dataset_record
    from gr00t.rl.data_collection.robot_frames import pack_control_frame

    record = dataset_record()
    record['ee_recording_mode'] = 'physical'
    record['action_semantics_version'] = ACTION_SEMANTICS_VERSION
    record['post']['ee_goal_cart_world'][:] = torch.tensor([.65, .12, .8])
    record['post']['ee_goal_orn_quat_world'][:] = torch.tensor([0., 1., 0., 0.])
    state, action = pack_control_frame(record['pre'], record['post'], arm_ids=record['arm_joint_ids'], b2_ids=record['b2_joint_ids'], gripper_id=18, joint_mode=torch.zeros(60, dtype=torch.bool))
    record['observation_state'], record['action'] = state, action
    return record


@pytest.mark.parametrize('overwrite_a', [False, True])
def test_pick_parquet_round_trip_and_duplicate_b_rejection(tmp_path, overwrite_a):
    import json
    import pyarrow.parquet as pq
    from gr00t.rl.tests.episode_fixtures import export_pick_episode

    record = _new_pick_record()
    if overwrite_a:
        record['action'][:, 5:14] = record['action'][:, 16:25]
    report = export_pick_episode(
        tmp_path, {'seed': 1, 'target_semantics': {'object_category': 'apple', 'support_category': 'table'}, 'asset': {}, 'distractors': []},
        record, {'success': True, 'mode': 'canonical', 'acceptance_diagnostics': {}}, {'accepted': True},
    )
    assert report['accepted_episodes'] == int(not overwrite_a)
    assert report['action_semantics_version'] == ACTION_SEMANTICS_VERSION
    if overwrite_a:
        assert 'raw_command_pose_does_not_match_action_a' in report['episodes'][0]['reasons']
    else:
        saved = np.asarray(pq.read_table(tmp_path/'data/chunk-000/episode_000000.parquet')['action'].to_pylist())
        np.testing.assert_array_equal(saved, record['action'])
        assert not np.array_equal(saved[:, 5:14], saved[:, 16:25])
        audit = pq.read_table(tmp_path/'raw_audit/chunk-000/episode_000000.parquet')
        np.testing.assert_array_equal(audit['ee_goal_orn_quat_world'].to_pylist(), record['post']['ee_goal_orn_quat_world'])
        assert json.loads((tmp_path/'meta/info.json').read_text())['action_semantics_version'] == ACTION_SEMANTICS_VERSION


def test_old_recording_is_never_relabelled_as_raw_command():
    assert action_semantics_metadata(LEGACY_ACTION_SEMANTICS_VERSION)['arm_action_semantics']['action[5:14]'] == 'joint_target_fk_alias'
    assert action_audit_reasons(np.zeros((2, 25)), {}, LEGACY_ACTION_SEMANTICS_VERSION) == []
    assert action_audit_reasons(np.zeros((2, 25)), {}, ACTION_SEMANTICS_VERSION)


def test_changing_only_raw_command_does_not_change_b_or_joint_targets():
    from gr00t.rl.data_collection.robot_frames import pack_control_frame
    record = _new_pick_record()
    post = {key: value.clone() for key, value in record['post'].items()}
    original_joint_targets = post['arm_position_target'].clone()
    post['ee_goal_cart_world'] += torch.tensor([.1, -.05, .07])
    post['ee_goal_orn_quat_world'][:] = torch.tensor([1., 0., 0., 0.])
    _, changed = pack_control_frame(record['pre'], post, arm_ids=record['arm_joint_ids'], b2_ids=record['b2_joint_ids'], gripper_id=18)
    assert not torch.equal(changed[:, 5:14], record['action'][:, 5:14])
    torch.testing.assert_close(changed[:, 16:25], record['action'][:, 16:25], atol=0, rtol=0)
    torch.testing.assert_close(post['arm_position_target'], original_joint_targets, atol=0, rtol=0)


def test_shard_aggregation_refuses_to_mix_old_and_new_action_meanings(tmp_path):
    import json
    from gr00t.rl.data_collection.schema import SCHEMA_VERSION
    from gr00t.rl.data_collection.dataset_review import aggregate_standard_shards
    for seed, version in [(1, ACTION_SEMANTICS_VERSION), (2, LEGACY_ACTION_SEMANTICS_VERSION)]:
        folder = tmp_path/f'shards/episode-seed{seed}/meta'
        folder.mkdir(parents=True)
        (folder/'acceptance_report.json').write_text(json.dumps({
            'schema_version': SCHEMA_VERSION, 'action_semantics_version': version,
            'episodes': [{'seed': seed, 'accepted': False, 'frames': 0, 'reasons': ['test']}],
        }))
    with pytest.raises(ValueError, match='mixed action_semantics_version'):
        aggregate_standard_shards(tmp_path, [1, 2], camera_mount_position_noise_m=0,
                                  camera_mount_rotation_noise_deg=0, collection_wall_time_s=0)


def test_equal_a_and_b_are_valid_when_their_sources_match(tmp_path):
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    from gr00t.rl.robot_control.motion_math import _euler_xyz_quat
    from gr00t.rl.data_collection.robot_frames import pack_control_frame
    from gr00t.rl.tests.episode_fixtures import export_pick_episode

    record = _new_pick_record()
    root = record['pre']['root_states']
    position, rotation, _ = b2z1_gripper_pose_and_jacobian(
        root[:, :3], root[:, [4, 5, 6, 3]], record['post']['arm_position_target'],
    )
    # Only this fixture constructs an original command at the exact reachable
    # FK pose, representing perfect IK tracking; production A never uses FK.
    rpy = torch.stack((torch.atan2(rotation[:, 2, 1], rotation[:, 2, 2]),
                       torch.atan2(-rotation[:, 2, 0], torch.hypot(rotation[:, 2, 1], rotation[:, 2, 2])),
                       torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])), -1)
    record['post']['ee_goal_cart_world'] = position
    record['post']['ee_goal_orn_quat_world'] = _euler_xyz_quat(rpy)
    state, action = pack_control_frame(record['pre'], record['post'], arm_ids=record['arm_joint_ids'], b2_ids=record['b2_joint_ids'], gripper_id=18)
    torch.testing.assert_close(action[:, 5:14], action[:, 16:25], atol=1e-6, rtol=0)
    # Also exercise bit-for-bit equality, within the same valid pose tolerance.
    action[:, 5:14] = action[:, 16:25]
    record['observation_state'], record['action'] = state, action
    report = export_pick_episode(
        tmp_path, {'seed': 1, 'target_semantics': {'object_category': 'apple', 'support_category': 'table'}, 'asset': {}, 'distractors': []},
        record, {'success': True, 'mode': 'canonical', 'acceptance_diagnostics': {}}, {'accepted': True},
    )
    assert report['accepted_episodes'] == 1
    assert report['episodes'][0]['reasons'] == []
