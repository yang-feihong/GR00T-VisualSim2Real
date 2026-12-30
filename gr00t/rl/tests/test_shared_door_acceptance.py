"""One acceptance contract for expert and mixed-policy door trajectories."""
import ast
from pathlib import Path

import numpy as np
import pytest

from gr00t.rl.data_collection.door_acceptance import evaluate_door_episode
from gr00t.rl.data_collection.episode import EpisodeData


def episode(*, mixed=False):
    n = 240
    stages = np.full(n, 'PASS_THROUGH_DOORWAY', dtype=object)
    stages[:60] = 'APPROACH_HANDLE'
    stages[60:90] = 'GRASP_HANDLE'
    stages[90:100] = 'PRESS_HANDLE'
    stages[100:110] = 'RESET_HANDLE'
    stages[110:130] = 'STOW_ARM_AND_CLOSE_GRIPPER'
    action = np.zeros((n, 25), dtype=np.float32)
    action[:, 3] = 1
    action[60:130, 3] = 0
    times = np.arange(n, dtype=np.int64) * 20_000_000
    audit = dict(task_stage=stages, sim_time_ns=times,
        base_image_capture_time_ns=times.copy(), wrist_image_capture_time_ns=times.copy(),
        handle_position=np.full(n, np.deg2rad(25)), door_edge_gap_m=np.zeros(n),
        arm_joint_position=np.zeros((n, 6)), arm_joint_velocity=np.zeros((n, 6)),
        root_linear_velocity_world=np.zeros((n, 3)), root_angular_velocity_world=np.zeros((n, 3)),
        door_hinge_velocity=np.zeros(n), gripper_feedback=np.zeros(n),
        gripper_target_dispatched=np.zeros(n), arm_joint_target_dispatched=np.zeros((n, 6)),
        robot_clear_of_door=np.arange(n) >= 150)
    sources = ['model'] * 140 + ['expert'] * 100 if mixed else ['expert'] * n
    return EpisodeData(episode_index=0, seed=1, observation_state=np.zeros((n, 58)),
        action=action, raw_audit=audit, event_frames=dict(handle_unlocked=80, robot_clear=150),
        outcome=dict(terminal_success=True), provenance=dict(images_enabled=True),
        diagnostics=dict(control_sources=sources))


def reasons(e):
    return evaluate_door_episode(e, ee_recording_mode='physical')[0]


def contact(frame, *, handle=False, penetration=0):
    return dict(frame_index=frame,
        body_a_path='/World/envs/env_0/Robot/' + ('link06' if handle else 'base'),
        body_b_path='/World/envs/env_0/' + ('door/door_handle' if handle else 'obstacle'),
        max_contact_force=1., max_normal_impulse=.02, max_penetration_depth=penetration)


@pytest.mark.parametrize('mixed', [False, True])
def test_both_modes_share_the_retained_rules_and_do_not_require_open_door_or_middle_snapshot(mixed):
    e = episode(mixed=mixed)
    e.diagnostics['dagger'] = dict(terminal=dict(door_open=False, middle_joint_error_rad=1.))
    # No two-cycle pattern, 20 mm gap, finger contacts or fixed transition count.
    assert reasons(e) == []


@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('field', ['success', 'self_collision', 'unlock', 'handle', 'clear_event',
                                   'clear_tail', 'sim_time', 'camera_time', 'joint_velocity', 'arm_mode'])
def test_global_requirements_apply_to_model_and_expert_frames(mixed, field):
    e = episode(mixed=mixed)
    expected = {
        'success': 'task_incomplete', 'self_collision': 'self_collision_dynamics_changed',
        'unlock': 'handle_never_unlocked_latch', 'handle': 'handle_never_reached_20deg',
        'clear_event': 'robot_never_cleared_door_plane', 'clear_tail': 'missing_50_frame_terminal_hold',
        'sim_time': 'invalid_50hz_sim_timestamps', 'camera_time': 'camera_timestamps_outside_10ms_tolerance',
        'joint_velocity': 'arm_velocity_position_inconsistent', 'arm_mode': 'illegal_arm_mode_1_1'}[field]
    if field == 'success': e.outcome['terminal_success'] = False
    elif field == 'self_collision': e.provenance['self_collisions_enabled'] = True
    elif field == 'unlock': e.event_frames.pop('handle_unlocked')
    elif field == 'handle': e.raw_audit['handle_position'][:] = 0
    elif field == 'clear_event': e.event_frames.pop('robot_clear')
    elif field == 'clear_tail': e.raw_audit['robot_clear_of_door'][-1] = False
    elif field == 'sim_time': e.raw_audit['sim_time_ns'][5] += 1
    elif field == 'camera_time': e.raw_audit['wrist_image_capture_time_ns'][5] += 10_000_001
    elif field == 'joint_velocity': e.raw_audit['arm_joint_position'][5:, 0] = .1
    elif field == 'arm_mode': e.action[5, 4] = 1
    assert any(r.startswith(expected) for r in reasons(e))


@pytest.mark.parametrize('sources', [[], ['expert'] * 239, ['human'] * 240])
def test_missing_or_invalid_sources_are_not_silently_treated_as_expert(sources):
    e = episode(); e.diagnostics['control_sources'] = sources
    assert 'control_sources_missing_or_misaligned' in reasons(e)


def test_historical_expert_data_can_omit_sources_but_still_gets_expert_checks():
    e = episode()
    e.diagnostics.pop('control_sources')
    assert reasons(e) == []
    e.action[5, 14] = -.1
    assert 'gripper_not_closed_during_approach' in reasons(e)
    assert 'control_sources' not in e.diagnostics


@pytest.mark.parametrize('mixed_marker', ['provenance', 'diagnostics'])
def test_historical_dagger_missing_sources_cannot_use_expert_compatibility(mixed_marker):
    e = episode(mixed=True); e.diagnostics.pop('control_sources')
    if mixed_marker == 'provenance': e.provenance['dagger'] = {'task': 'push'}
    else: e.diagnostics['dagger'] = {}
    assert 'control_sources_missing_or_misaligned' in reasons(e)


def test_new_pure_expert_collection_requires_the_recorded_per_frame_annotations():
    e = episode(); e.provenance['control_source_annotation_version'] = 1
    assert reasons(e) == []
    e.diagnostics.pop('control_sources')
    assert 'control_sources_missing_or_misaligned' in reasons(e)


def test_seed0_handoff_hold_does_not_count_as_an_expert_gripper_command():
    e = episode()
    e.diagnostics['control_sources'][:3] = ['model'] * 3
    e.diagnostics['dagger'] = dict(switches=[dict(event='ee_handoff', step=3)])
    e.action[2:4, 14] = .007147669792175293
    assert reasons(e) == []
    _, boundary, _ = evaluate_door_episode(e, ee_recording_mode='physical')
    assert boundary.physical_phase[2:4] == ('model', 'handoff_hold')
    # The same nonzero value on a real expert frame is still a violation.
    e.action[4, 14] = .007147669792175293
    assert 'gripper_not_closed_during_approach' in reasons(e)


def test_handoff_exemption_requires_the_recorded_hold_not_just_expert_ownership():
    e = episode()
    e.diagnostics['control_sources'][:3] = ['model'] * 3
    e.action[2:4, 14] = .007147669792175293
    assert 'gripper_not_closed_during_approach' in reasons(e)


@pytest.mark.parametrize('initial', [-.01976025104522705, -.05, .03])
def test_inherited_gripper_closes_at_the_actual_execution_limit(initial):
    from gr00t.rl.robot_control.motion_limits import GRIPPER_COMMAND_MAX_SPEED_RAD_S
    e = episode()
    e.diagnostics['control_sources'][:3] = ['model'] * 3
    e.diagnostics['dagger'] = dict(switches=[dict(event='ee_handoff', step=3)])
    e.action[2:4, 14] = initial
    previous = initial
    for frame in range(4, 10):
        previous += np.clip(-previous, -GRIPPER_COMMAND_MAX_SPEED_RAD_S/50,
                            GRIPPER_COMMAND_MAX_SPEED_RAD_S/50)
        e.action[frame, 14] = previous
    assert reasons(e) == []
    # Reopening after reaching zero cannot reuse the inherited closing allowance.
    e.action[10, 14] = -.002
    assert 'gripper_not_closed_during_approach' in reasons(e)


def test_inherited_gripper_cannot_stall_or_open_more_during_expert_approach():
    e = episode()
    e.diagnostics['control_sources'][:3] = ['model'] * 3
    e.diagnostics['dagger'] = dict(switches=[dict(event='ee_handoff', step=3)])
    e.action[2:5, 14] = -.04
    assert 'gripper_not_closed_during_approach' in reasons(e)
    e.action[4, 14] = -.06
    assert 'gripper_not_closed_during_approach' in reasons(e)


def test_long_handoff_is_not_expert_execution_but_penetration_is_still_checked():
    e = episode(mixed=True)
    e.diagnostics['dagger'] = dict(switches=[dict(event='ee_handoff', step=195)])
    e.raw_contacts = [contact(195)]
    assert reasons(e) == []
    e.raw_contacts = [contact(195, handle=True, penetration=.004)]
    assert any(r.startswith('contact_penetration_limit_exceeded:') for r in reasons(e))


@pytest.mark.parametrize('model', [False, True])
def test_arm_target_round_trips_are_only_rejected_inside_expert_execution(model):
    e = episode(mixed=model)
    e.raw_audit['arm_joint_target_dispatched'][100, 4] = .06
    actual, _, metrics = evaluate_door_episode(e, ee_recording_mode='physical')
    assert any(r.startswith('arm_target_short_round_trip:') for r in actual) is (not model)
    assert metrics['control']['arm_short_round_trip_count'] == (0 if model else 1)


def test_arm_target_round_trip_cannot_use_model_frames_as_its_return_witness():
    e = episode()
    e.diagnostics['control_sources'][100:102] = ['model'] * 2
    e.raw_audit['arm_joint_target_dispatched'][99:102, 4] = .06
    assert reasons(e) == []


def test_arm_target_round_trip_cannot_cross_a_recorded_handoff_hold():
    e = episode()
    e.diagnostics['dagger'] = dict(switches=[dict(event='ee_handoff', step=105)])
    e.raw_audit['arm_joint_target_dispatched'][104:106, 4] = .06
    assert reasons(e) == []


def test_actual_expert_round_trip_after_a_model_segment_still_fails():
    e = episode(mixed=True)
    e.raw_audit['arm_joint_target_dispatched'][150, 4] = .06
    assert any(r.startswith('arm_target_short_round_trip:') for r in reasons(e))


def test_base_command_check_is_not_removed_by_the_expert_only_arm_rule():
    e = episode(mixed=True)
    e.action[98:103, 0] = -.1
    e.action[100, 0] = .1
    assert any(r.startswith('base_command_short_round_trip:') for r in reasons(e))


@pytest.mark.parametrize('field', ['task_stage', 'arm_joint_position', 'root_linear_velocity_world',
                                  'robot_clear_of_door', 'sim_time_ns'])
def test_incomplete_audit_is_rejected_without_breaking_terminal_save(field):
    e = episode(mixed=True)
    e.raw_audit[field] = e.raw_audit[field][:-1]
    assert 'raw_audit_shape_mismatch:' + field in reasons(e)


def test_repeated_model_to_expert_handoffs_each_get_their_own_contact_grace():
    e = episode()
    e.diagnostics['control_sources'][60:70] = ['model'] * 10
    e.diagnostics['control_sources'][130:140] = ['model'] * 10
    for frame, rejected in [(69, False), (70, False), (119, False), (120, True),
                            (140, False), (189, False), (190, True)]:
        e.raw_contacts = [contact(frame)]
        assert any(r.startswith('abnormal_environment_contact:') for r in reasons(e)) is rejected


@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('field', ['base', 'arm', 'gripper', 'inactive', 'reset'])
def test_final_fifty_frame_stability_is_required_in_both_modes(mixed, field):
    e = episode(mixed=mixed)
    if field == 'base': e.raw_audit['root_linear_velocity_world'][-25, 0] = .1
    elif field == 'arm': e.raw_audit['arm_joint_position'][-25:, 0] = .1
    elif field == 'gripper': e.raw_audit['gripper_feedback'][-25:] = .1
    elif field == 'inactive': e.action[-25, 3] = 0
    elif field == 'reset': e.action[-25, 4] = 1
    assert reasons(e)


@pytest.mark.parametrize('model', [False, True])
@pytest.mark.parametrize('field', ['phase', 'approach_gripper', 'stop', 'handle_base',
                                  'handle_reset', 'reopen', 'hold', 'reset_twice'])
def test_expert_rules_are_scoped_to_expert_ownership(model, field):
    e = episode(mixed=model)
    expected = {'phase': 'expert_frames_outside_three_phases',
        'approach_gripper': 'gripper_not_closed_during_approach', 'stop': 'approach_missing_25_frame_stop',
        'handle_base': 'base_moved_during_handle_press', 'handle_reset': 'arm_reset_during_handle_press',
        'reopen': 'grasp_high_level_target_reopening', 'hold': 'grasp_hold_high_level_target_not_zero',
        'reset_twice': 'stage3_reset_reentered'}[field]
    if field == 'phase': e.raw_audit['task_stage'][5] = 'UNKNOWN'
    elif field == 'approach_gripper': e.action[5, 14] = -.1
    elif field == 'stop': e.action[59, 0] = .1
    elif field == 'handle_base': e.action[70, 0] = .1
    elif field == 'handle_reset': e.action[70, 4] = 1
    elif field == 'reopen': e.raw_audit['gripper_target_dispatched'][61:64] = [-.1, -.05, -.1]
    elif field == 'hold': e.raw_audit['gripper_target_dispatched'][95] = -.1
    elif field == 'reset_twice':
        e.action[131:133, 4] = e.action[136:138, 4] = 1
        e.action[130:140, 3] = 0
    actual = reasons(e)
    assert any(r.startswith(expected) for r in actual) is (not model)
    if model: assert actual == []


@pytest.mark.parametrize('frame,rejected', [(0, False), (139, False), (140, False), (189, False), (190, True)])
def test_abnormal_contacts_resume_exactly_one_second_after_takeover(frame, rejected):
    e = episode(mixed=True); e.raw_contacts = [contact(frame)]
    assert any(r.startswith('abnormal_environment_contact:') for r in reasons(e)) is rejected


def test_initial_expert_has_no_takeover_contact_grace():
    e = episode(); e.raw_contacts = [contact(0)]
    assert any(r.startswith('abnormal_environment_contact:') for r in reasons(e))


@pytest.mark.parametrize('frame', [5, 145, 195])
def test_penetration_is_never_exempted_by_model_ownership_or_contact_grace(frame):
    e = episode(mixed=True); e.raw_contacts = [contact(frame, handle=True, penetration=.004)]
    assert any(r.startswith('contact_penetration_limit_exceeded:') for r in reasons(e))


def test_expert_phases_may_repeat_after_model_handoffs_without_fixed_entry_counts():
    e = episode()
    e.raw_audit['task_stage'][130:140] = 'APPROACH_HANDLE'
    e.diagnostics['control_sources'][120:130] = ['model'] * 10
    e.diagnostics['control_sources'][140:150] = ['model'] * 10
    assert reasons(e) == []


def test_camera_disabled_canonical_still_uses_the_same_policy():
    e = episode(); e.provenance['images_enabled'] = False
    e.raw_audit['wrist_image_capture_time_ns'][:] = -1
    assert reasons(e) == []


def test_runtime_and_replay_import_the_same_acceptance_function():
    for name in ('runtime.py', 'replay.py'):
        tree = ast.parse((Path(__file__).parents[1] / 'auto_open' / name).read_text())
        imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                   and any(alias.name == 'evaluate_door_episode' for alias in node.names)]
        assert len(imports) == 1
        assert imports[0].module == 'gr00t.rl.data_collection.door_acceptance'


@pytest.mark.parametrize('mixed', [False, True])
def test_moving_door_does_not_block_terminal_hold_or_acceptance(mixed):
    e = episode(mixed=mixed)
    e.raw_audit['door_hinge_velocity'][:] = np.deg2rad(90.)
    assert reasons(e) == []
