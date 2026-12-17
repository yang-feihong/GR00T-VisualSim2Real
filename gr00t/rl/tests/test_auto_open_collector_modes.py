from types import SimpleNamespace

import numpy as np
import pytest

from gr00t.rl.data_collection.auto_open_collector import (
    AutoOpenStandardEpisodeCollector,
)


def _collector(*, joint_mode=True):
    collector = AutoOpenStandardEpisodeCollector.__new__(AutoOpenStandardEpisodeCollector)
    collector.env = SimpleNamespace(
        teleop_arm_joint_control_mask=np.asarray([joint_mode], dtype=bool)
    )
    collector.env_id = 0
    collector.controller = SimpleNamespace(
        middle_arm_joint_target=np.asarray([-1.57, 1.60, -0.63, -1.10, 0.0, 0.0], dtype=np.float32)
    )
    collector.arm_indices = np.arange(6, dtype=np.int64)
    collector._middle_preset_interval = False
    collector._middle_preset_reset_complete = False
    collector._middle_preset_stable_frames = 0
    return collector


def _snapshot(position, velocity=None):
    return {
        "dof_pos": np.asarray(position, dtype=np.float32),
        "dof_vel": np.zeros(6, dtype=np.float32)
        if velocity is None
        else np.asarray(velocity, dtype=np.float32),
        "arm_velocity": np.zeros(6, dtype=np.float32)
        if velocity is None
        else np.asarray(velocity, dtype=np.float32),
    }


def test_cartesian_control_is_active():
    collector = _collector(joint_mode=False)

    assert collector._mode_flags(_snapshot(np.zeros(6)), np.zeros(6)) == (
        False,
        False,
    )


def test_joint_hold_is_inactive():
    collector = _collector()
    hold_target = np.full(6, 0.25, dtype=np.float32)

    assert collector._mode_flags(_snapshot(hold_target), hold_target) == (True, False)


def test_middle_preset_motion_is_reset():
    collector = _collector()
    middle = collector.controller.middle_arm_joint_target

    assert collector._mode_flags(_snapshot(middle + 0.10), middle) == (False, True)
    assert collector._mode_flags(_snapshot(middle, velocity=np.full(6, 0.10)), middle) == (
        False,
        True,
    )


def test_settled_middle_preset_is_inactive():
    collector = _collector()
    middle = collector.controller.middle_arm_joint_target

    assert collector._mode_flags(_snapshot(middle + 0.01), middle) == (True, False)


def test_middle_preset_reset_completion_is_latched_across_velocity_noise():
    collector = _collector()
    middle = collector.controller.middle_arm_joint_target

    assert collector._mode_flags(_snapshot(middle + 0.10), middle) == (False, True)
    for _ in range(9):
        assert collector._mode_flags(_snapshot(middle), middle) == (False, True)
    assert collector._mode_flags(_snapshot(middle), middle) == (True, False)
    assert collector._mode_flags(_snapshot(middle, velocity=np.full(6, 0.20)), middle) == (
        True,
        False,
    )


def test_last_recorded_root_keeps_each_terminal_time_and_does_not_alias_later_state():
    from collections import defaultdict
    for stage,expected_frame,expected_x in [('APPROACH_HANDLE',8,2.),('FAILURE',7,1.),('SUCCESS',7,1.)]:
        collector=_collector()
        pre=np.zeros(13,dtype=np.float32);pre[0]=1.;pre[3]=1.
        post=pre.copy();post[0]=2.;post[7]=.031
        collector._pending=dict(snapshot={'root':pre},high=np.zeros(10),stage_name=stage,
            frame_index=7,sim_time_ns=140000000)
        collector._mode_flags=lambda *args,**kwargs:(True,False)
        collector._record_events=lambda *args:None
        collector.actions=[];collector.contacts=[];collector.audit=defaultdict(list)
        collector.timing=defaultdict(float)
        collector._append_post_state_audit=lambda *args:None
        state=dict(root_states=post[None],arm_position_target=np.zeros((1,6)),
            arm_raw_position_target=np.zeros((1,6)),base_command=np.zeros((1,3)),
            gripper_command=np.zeros((1,1)),gripper_actuator_target=np.zeros((1,1)),
            ee_goal_cart_world=np.zeros((1,3)),ee_goal_orn_quat_world=np.array([[1.,0.,0.,0.]]))
        collector.complete_after_step({'state':state},contacts=[],
            target_height_invariant_pose=np.zeros(9),command_height_invariant_pose=np.zeros(9))
        pre[:]=-10.;post[:]=-20.
        assert collector.last_root_state[0]==expected_x
        assert collector.last_root_state_frame_index==expected_frame
        assert collector.last_root_state_source==('post_physics' if stage=='APPROACH_HANDLE' else 'pre_physics_terminal')


def test_zero_step_root_diagnostics_keep_full_initial_velocities():
    import pytest
    collector=_collector()
    collector.last_root_state=None
    initial=np.arange(13,dtype=np.float32)
    root,frame,source=collector.recorded_root_state(initial)
    initial[:]=-1.
    assert root.shape==(13,) and np.array_equal(root[7:13],np.arange(7,13))
    assert frame==0 and source=='initial_before_control'
    with pytest.raises(ValueError,match='13 values'):
        collector.recorded_root_state(np.zeros(7))


def test_eight_episode_writers_accept_one_render_batch_without_rendering_again():
    from collections import defaultdict
    from gr00t.rl.data_collection.schema import camera_streams_for_mode

    streams = camera_streams_for_mode('dual')
    calls = []
    def render_batch(rows, rig_names):
        calls.append(tuple(rows))
        return {row: {name: [np.full(spec['source_shape'], row * 13 + index * 91,
                                    dtype=np.uint8)]
                      for index, (name, spec) in enumerate(streams.items())}
                for row in rows}
    def render_single(**kwargs):
        raise AssertionError('an episode writer rendered the batch a second time')
    manager = SimpleNamespace(enabled=True, render_images_batch=render_batch,
        render_images=render_single,
        last_capture_timing={row: {name: dict(render_start_monotonic_ns=100,
            readback_end_monotonic_ns=200) for name in streams} for row in range(8)})
    rendered = manager.render_images_batch(list(range(8)), tuple(streams))
    for row in range(8):
        collector = AutoOpenStandardEpisodeCollector.__new__(AutoOpenStandardEpisodeCollector)
        collector.runner = SimpleNamespace(rgb_camera_manager=manager)
        collector.env_id = row
        collector.capture_images = True
        collector.camera_mode = 'dual'
        collector.camera_streams = streams
        collector._pending = None
        collector.states = []
        collector.images = defaultdict(list)
        collector.timing = defaultdict(float)
        collector.video_staging_root = None
        collector._snapshot_state = lambda state: {'packed_state': np.asarray([state['row']])}
        collector._append_state_audit = lambda *args: None
        collector._augment_data_fisheye_borders = lambda frames: frames
        collector.capture_before_step({'row': row}, np.zeros(10), door_gap_m=1.,
            stage_name='APPROACH_HANDLE', begin_contact_tick=False,
            rendered_images=rendered[row])
        for index, spec in enumerate(streams.values()):
            image = collector.images[spec['key']][0]
            assert tuple(image.shape) == tuple(spec['shape'])
            assert np.all(image == row * 13 + index * 91)
        assert collector.states[0].tolist() == [row]
        assert len(collector.camera_timing) == 2
        assert all(record['source_sim_time_ns'] == 0 for record in collector.camera_timing)
    assert calls == [tuple(range(8))]


@pytest.mark.parametrize("camera_mode", ["dual", "six"])
def test_single_episode_image_reading_still_uses_its_existing_renderer(camera_mode):
    from gr00t.rl.data_collection.schema import camera_streams_for_mode
    streams = camera_streams_for_mode(camera_mode)
    calls = []
    def render_single(**kwargs):
        calls.append(kwargs)
        return {name: [np.full(spec['source_shape'], index, dtype=np.uint8)]
                for index, (name, spec) in enumerate(streams.items())}
    collector = AutoOpenStandardEpisodeCollector.__new__(AutoOpenStandardEpisodeCollector)
    collector.runner = SimpleNamespace(rgb_camera_manager=SimpleNamespace(enabled=True,
        render_images=render_single))
    collector.env_id = 3
    collector.camera_streams = streams
    images = collector._read_current_images()
    assert calls == [dict(env_id=3, rig_names=tuple(streams), update=True)]
    assert set(images) == set(streams)
