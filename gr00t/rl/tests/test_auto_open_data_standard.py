
from gr00t.rl.data_collection.episode import EpisodeData
import math
import json

import numpy as np
import pytest

from gr00t.rl.data_collection.schema import ACTION_NAMES, OBSERVATION_STATE_NAMES, dataset_tool_quaternion_from_gripper_quaternion, height_invariant_pose, dataset_tool_pose_from_gripper_pose, pack_action, pack_observation_state, transform_dataset_images, camera_streams_for_mode, transform_collection_images
from gr00t.rl.data_collection.auto_open_standard import derive_stage_boundaries
from gr00t.rl.data_collection.dataset import DatasetWriter
from gr00t.rl.data_collection.door_acceptance import _contact_acceptance_summary, _episode_acceptance_metrics, _grasp_hold_targets_valid, _gripper_release_start, _gripper_sequence_reasons, _physical_acceptance_reasons, _short_round_trips
from gr00t.rl.data_collection.dataset_review import aggregate_standard_shards, write_six_camera_mosaics
from gr00t.rl.data_collection.recording import StreamingVideoEncoder, _verify_video
from gr00t.rl.data_collection.auto_open_collector import AutoOpenStandardEpisodeCollector
from gr00t.rl.data_collection.robot_targets import batched_target_height_invariant_poses
from gr00t.rl.data_collection.contact_audit import (
    ContactPairMaximum,
    aggregate_contact_pair_maxima,
)


def _yaw_quaternion(yaw):
    return np.asarray((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))


def test_grasp_hold_accepts_only_continued_closing_slew():
    stages = np.array(["GRASP_HANDLE"] + ["PRESS_HANDLE"] * 6 + ["OPEN_DOOR_WITH_HANDLE"] * 3)
    targets = np.minimum(-0.10319832 + .016 * np.arange(len(stages)), 0.)
    assert _grasp_hold_targets_valid(stages, targets)
    assert _grasp_hold_targets_valid(stages, np.zeros(len(stages)))
    for frame, invalid in ((1, -.11), (1, -.05), (2, -.08719832),
                           (3, float("nan")), (3, float("inf")),
                           (7, -.01), (8, .01)):
        broken = targets.copy()
        broken[frame] = invalid
        assert not _grasp_hold_targets_valid(stages, broken)
    assert not _grasp_hold_targets_valid(stages[:4], targets[:4])
    broken_stages = stages.copy()
    broken_stages[0] = "UNKNOWN_STAGE"
    assert not _grasp_hold_targets_valid(broken_stages, targets)
    broken_stages[0] = "GRASP_HANDLE"
    broken_stages[1:7] = "OPEN_DOOR_WITH_HANDLE"
    assert not _grasp_hold_targets_valid(broken_stages, targets)


@pytest.mark.parametrize("grasp_peak,release_peak", [(.0005, .0003), (.005, .02), (.75, .57), (1.2, 1.8)])
def test_gripper_accepts_two_complete_cycles_without_a_peak_aperture_requirement(grasp_peak, release_peak):
    commands = [0., -grasp_peak/2, -grasp_peak, -grasp_peak/2, 0., 0.,
                -release_peak/2, -release_peak, -release_peak/2, 0., 0.]
    assert _gripper_sequence_reasons(commands) == []
    assert _gripper_release_start(commands) == 6


@pytest.mark.parametrize("commands", [
    [], [0., 0., 0.], [0., -.4, 0.],  # Fewer than two cycles.
    [0., -.4, 0., -.2],  # The second opening never closes.
    [0., -.4, -.1, -.3, 0.],  # A partial closure does not complete the first cycle.
    [-.4, 0., -.2, 0.],  # An initial closed command is required.
    [0., -.4, 0., -.2, float("nan"), 0.],
    [0., -.4, 0., -float("inf"), 0.],
    [0., -.4, 0., .2, 0.],  # The recorded command convention opens in the negative direction.
])
def test_gripper_rejects_missing_or_incomplete_open_close_cycles(commands):
    assert _gripper_sequence_reasons(commands) == ["invalid_gripper_closed_open_grasp_open_closed_sequence"]


@pytest.mark.parametrize("tail", [[-.1], [-.1, 0.]])
def test_gripper_rejects_a_third_opening_after_two_complete_cycles(tail):
    assert _gripper_sequence_reasons([0., -.4, 0., -.2, 0.] + tail) == [
        "gripper_reopened_after_final_close"]


def test_gripper_release_starts_only_after_the_first_complete_cycle():
    assert _gripper_release_start([0., -.4, -.1, -.3, 0.]) is None
    assert _gripper_release_start([0., -.4, 0., -.001]) == 3


def _fsm_stage_names(frames, stage2_start, stage3_start):
    stages = np.full(frames, "APPROACH_HANDLE", dtype=object)
    stages[stage2_start:stage3_start] = "GRASP_HANDLE"
    stages[stage3_start:] = "MOVE_TO_PANEL_STATION"
    return stages


def _yaw_matrix(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


def _roll_matrix(roll):
    c, s = math.cos(roll), math.sin(roll)
    return np.asarray(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)))


def test_camera_modes_share_one_dynamic_image_contract():
    assert camera_streams_for_mode("none") == {}
    dual = camera_streams_for_mode("dual")
    six = camera_streams_for_mode("six")
    assert set(dual) == {"base_0_rgb", "left_wrist_0_rgb"}
    assert len(six) == 6
    source = {
        name: np.full(stream["source_shape"], index, dtype=np.uint8)
        for index, (name, stream) in enumerate(six.items())
    }
    transformed = transform_collection_images(source, "six")
    assert set(transformed) == {stream["key"] for stream in six.values()}
    assert all(image.shape == (480, 640, 3) for image in transformed.values())


def test_six_camera_debug_mosaic_is_published_per_seed(tmp_path):
    root = tmp_path / "debug"
    meta = root / "shards/episode-seed1700/meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"task_type": "door"}))
    video_root = root / "shards/episode-seed1700/quarantine/videos"
    streams = camera_streams_for_mode("six")
    for index, stream in enumerate(streams.values()):
        path = video_root / stream["key"] / "chunk-000/episode_000000.mp4"
        encoder = StreamingVideoEncoder(path, (16, 16, 3))
        try:
            for frame in range(2):
                encoder.append(np.full((16, 16, 3), index * 30 + frame, dtype=np.uint8))
        finally:
            encoder.close()

    manifest = write_six_camera_mosaics(root)

    assert manifest == [
        {
            "seed": 1700,
            "frames": 2,
            "fps": 50,
            "layout": "3x2",
            "path": "six_camera_mosaics/seed1700_six_camera_mosaic.mp4",
            "frame_index_base": 0,
            "frame_identifier": "seed + camera label + frame index",
            "cameras": [
                "door_world_diagnostic",
                "door_panel_diagnostic",
                "door_panel_top_diagnostic",
                "robot_top_diagnostic",
                "trunk_front",
                "wrist",
            ],
        }
    ]
    output = root / manifest[0]["path"]
    _verify_video(output, (720, 1440, 3), 2)
    import av

    with av.open(str(output)) as container:
        for frame in container.decode(video=0):
            image = frame.to_ndarray(format="rgb24")
            for row in range(2):
                for col in range(3):
                    footer = image[row * 360 + 315:row * 360 + 352, col * 480:col * 480 + 300]
                    assert (footer > 200).all(-1).any()
    saved_manifest = json.loads((root / "six_camera_mosaics/manifest.json").read_text())
    assert saved_manifest == {"episodes": manifest}


def test_camera_mode_rejects_missing_or_extra_streams():
    with pytest.raises(ValueError):
        transform_collection_images({}, "dual")
    with pytest.raises(ValueError):
        camera_streams_for_mode("legacy")


def test_dataset_tool_pose_uses_single_offset_and_no_fixed_mesh_axis_roll():
    expected_rotation = _yaw_matrix(0.37)
    production_rotation = expected_rotation @ _roll_matrix(-math.pi / 2.0)
    production_position = np.asarray((0.42, -0.13, 0.91))

    position, rotation = dataset_tool_pose_from_gripper_pose(
        production_position, production_rotation, ee_recording_mode="legacy"
    )

    np.testing.assert_array_equal(position, production_position)
    np.testing.assert_allclose(rotation, expected_rotation, atol=1.0e-12)
    production_quaternion = np.asarray(
        (
            math.cos(-math.pi / 4.0),
            math.sin(-math.pi / 4.0),
            0.0,
            0.0,
        )
    )
    dataset_quaternion = dataset_tool_quaternion_from_gripper_quaternion(
        production_quaternion, ee_recording_mode="legacy"
    )
    np.testing.assert_allclose(dataset_quaternion, (1.0, 0.0, 0.0, 0.0), atol=1.0e-12)


def test_observation_packs_world_velocities_in_body_coordinates():
    packed = pack_observation_state(
        arm_position=np.zeros(6),
        arm_velocity=np.zeros(6),
        gripper_feedback=0.0,
        b2_position=np.zeros(12),
        b2_velocity=np.zeros(12),
        root_position_world=np.zeros(3),
        root_quaternion_wxyz=_yaw_quaternion(math.pi / 2.0),
        root_linear_velocity_world=np.asarray((1.0, 0.0, 0.0)),
        root_angular_velocity_world=np.asarray((0.0, 1.0, 0.0)),
        actual_tool_position_world=np.zeros(3),
        actual_tool_rotation_world=np.eye(3),
    )

    np.testing.assert_allclose(packed[43:46], (0.0, -1.0, 0.0), atol=1.0e-7)
    np.testing.assert_allclose(packed[46:49], (1.0, 0.0, 0.0), atol=1.0e-7)


def test_fixed_schema_dimensions_and_independent_commands():
    assert len(OBSERVATION_STATE_NAMES) == 58
    assert len(set(OBSERVATION_STATE_NAMES)) == 58
    assert len(ACTION_NAMES) == 25
    assert len(set(ACTION_NAMES)) == 25

    control = np.arange(9, dtype=np.float32)
    action = pack_action(
        base_command=np.asarray((0.1, -0.2, 0.3)),
        arm_teleop_inactive=False,
        arm_reset=False,
        height_invariant_ee=control + 10,
        control_height_invariant_ee=control,
        gripper_target=-math.pi / 3,
    )
    np.testing.assert_array_equal(action[5:14], control + 10)
    np.testing.assert_array_equal(action[16:25], control)
    assert action[15] == 0.0


def test_illegal_arm_mode_is_rejected():
    with pytest.raises(ValueError, match="cannot both be 1"):
        pack_action(
            base_command=np.zeros(3),
            arm_teleop_inactive=True,
            arm_reset=True,
            height_invariant_ee=np.zeros(9),
            control_height_invariant_ee=np.zeros(9),
            gripper_target=0.0,
        )


def test_height_invariant_pose_removes_global_xy_and_yaw_only():
    local_position = np.asarray((0.55, -0.08, 0.92))
    local_rotation = _yaw_matrix(0.3)
    reference = height_invariant_pose(
        np.asarray((1.0, 2.0, 0.48)),
        _yaw_quaternion(0.0),
        np.asarray((1.0, 2.0, 0.0)) + local_position,
        local_rotation,
    )
    global_yaw = 1.2
    rotated_position = np.asarray((8.0, -4.0, 0.0)) + _yaw_matrix(global_yaw) @ local_position
    transformed = height_invariant_pose(
        np.asarray((8.0, -4.0, 0.48)),
        _yaw_quaternion(global_yaw),
        rotated_position,
        _yaw_matrix(global_yaw) @ local_rotation,
    )
    np.testing.assert_allclose(transformed, reference, atol=1.0e-6, rtol=0.0)


def test_batched_target_pose_matches_scalar_collector_semantics():
    roots = np.asarray(
        (
            (1.2, -0.4, 0.51, 0.98, 0.01, -0.03, 0.19),
            (-0.8, 1.1, 0.47, 0.91, -0.04, 0.08, -0.39),
        ),
        dtype=np.float64,
    )
    roots[:, 3:7] /= np.linalg.norm(roots[:, 3:7], axis=1, keepdims=True)
    arms = np.asarray(
        ((0.1, -0.7, 0.8, -0.4, 0.3, -0.2), (-0.2, -0.5, 0.6, 0.1, -0.4, 0.2)),
        dtype=np.float64,
    )
    batched = batched_target_height_invariant_poses(roots, arms)
    scalar = []
    collector = object.__new__(AutoOpenStandardEpisodeCollector)
    for root, arm in zip(roots, arms):
        scalar.append(collector._target_height_invariant_pose({"root": root}, arm))
    np.testing.assert_array_equal(batched, np.asarray(scalar))


def test_observation_packer_is_finite_58_vector():
    state = pack_observation_state(
        arm_position=np.arange(6) * 0.1,
        arm_velocity=np.arange(6) * -0.1,
        gripper_feedback=-0.5,
        b2_position=np.arange(12) * 0.01,
        b2_velocity=np.arange(12) * -0.01,
        root_position_world=np.asarray((1.0, 2.0, 0.5)),
        root_quaternion_wxyz=_yaw_quaternion(0.2),
        root_linear_velocity_world=np.asarray((0.1, 0.2, 0.3)),
        root_angular_velocity_world=np.asarray((-0.1, -0.2, -0.3)),
        actual_tool_position_world=np.asarray((1.4, 2.1, 0.8)),
        actual_tool_rotation_world=np.eye(3),
    )
    assert state.shape == (58,)
    assert state.dtype == np.float32
    assert np.isfinite(state).all()


def test_camera_transform_has_exact_keys_shapes_and_rotation():
    base = np.arange(480 * 640 * 3, dtype=np.uint32).reshape(480, 640, 3)
    base = (base % 251).astype(np.uint8)
    wrist = np.zeros((480, 640, 3), dtype=np.uint8)
    transformed = transform_dataset_images({"base_0_rgb": base, "left_wrist_0_rgb": wrist})
    assert transformed["observation.images.base_0_rgb"].shape == (640, 480, 3)
    assert transformed["observation.images.left_wrist_0_rgb"].shape == (480, 640, 3)
    np.testing.assert_array_equal(transformed["observation.images.base_0_rgb"], np.rot90(base, 1))


def test_streaming_video_encoder_preserves_frame_count_with_background_worker(tmp_path):
    path = tmp_path / "episode.mp4"
    encoder = StreamingVideoEncoder(path, (16, 20, 3))
    for value in range(12):
        encoder.append(np.full((16, 20, 3), value, dtype=np.uint8))
    encoder.close()

    assert encoder.frame_count == 12
    assert encoder.encode_wall_s > 0.0
    _verify_video(path, (16, 20, 3), 12)


def test_three_stage_boundaries_are_half_open_and_terminal_hold_is_retained():
    frames = 145
    base = np.zeros((frames, 3), dtype=np.float32)
    base[10:40, 0] = 0.2
    base[90:95, 0] = 0.2
    inactive = np.ones(frames, dtype=bool)
    inactive[:90] = False
    reset = np.zeros(frames, dtype=bool)
    reset[10:20] = True
    gripper = np.zeros(frames, dtype=np.float32)
    robot_clear = np.zeros(frames, dtype=bool)
    robot_clear[90:] = True

    result = derive_stage_boundaries(
        autoopen_stages=_fsm_stage_names(frames, 65, 90),
        base_commands=base,
        arm_teleop_inactive=inactive,
        arm_reset=reset,
        gripper_targets=gripper,
        terminal_robot_clear=robot_clear,
    )
    assert result.quarantine_reasons == ()
    assert result.boundaries["approach"].start_frame == 0
    assert result.boundaries["approach"].stop_frame == 65
    assert result.boundaries["handle_press"].start_frame == 65
    assert result.boundaries["handle_press"].stop_frame == 90
    assert result.boundaries["traversal"].start_frame == 90
    assert result.boundaries["traversal"].stop_frame == 145
    assert result.physical_phase[95:] == ("terminal_hold",) * 50


@pytest.mark.parametrize("hold_frames", [49, 50, 56, 59, 100])
@pytest.mark.parametrize("interrupted_hold", [False, True])
def test_terminal_hold_is_a_minimum_and_keeps_all_frames(hold_frames, interrupted_hold):
    hold_start = 151 if interrupted_hold else 95
    frames = hold_start + hold_frames
    stable = np.zeros(frames, dtype=bool)
    if interrupted_hold:
        stable[95:150] = True
    stable[hold_start:] = True
    inactive = np.ones(frames, dtype=bool)
    inactive[65:90] = False
    result = derive_stage_boundaries(
        autoopen_stages=_fsm_stage_names(frames, 65, 90),
        base_commands=np.zeros((frames, 3)),
        arm_teleop_inactive=inactive,
        arm_reset=np.zeros(frames, dtype=bool),
        gripper_targets=np.zeros(frames),
        terminal_robot_clear=np.arange(frames) >= 90,
        terminal_actual_stable=stable,
    )
    assert result.boundaries["traversal"].stop_frame == frames
    assert len(result.physical_phase) == frames
    if hold_frames >= 50:
        assert result.quarantine_reasons == ()
        assert result.physical_phase[hold_start:] == ("terminal_hold",) * hold_frames
        assert result.physical_phase[hold_start - 1] == "traversal"
    else:
        assert result.quarantine_reasons == ("missing_50_frame_terminal_hold",)
        assert "terminal_hold" not in result.physical_phase


def test_terminal_boundary_requires_actual_stability_not_only_zero_command():
    frames = 146
    base = np.zeros((frames, 3), dtype=np.float32)
    base[10:40, 0] = 0.2
    base[90:95, 0] = 0.2
    inactive = np.ones(frames, dtype=bool)
    inactive[65:90] = False
    stable = np.ones(frames, dtype=bool)
    stable[:96] = False
    result = derive_stage_boundaries(
        autoopen_stages=_fsm_stage_names(frames, 65, 90),
        base_commands=base,
        arm_teleop_inactive=inactive,
        arm_reset=np.zeros(frames, dtype=bool),
        gripper_targets=np.zeros(frames),
        terminal_robot_clear=np.arange(frames) >= 90,
        terminal_actual_stable=stable,
    )
    assert result.quarantine_reasons == ()
    assert result.boundaries["traversal"].stop_frame == frames
    assert result.physical_phase[-50:] == ("terminal_hold",) * 50


def test_collector_records_shared_gpu_gap_without_recomputing_geometry():
    from types import SimpleNamespace
    from collections import defaultdict
    import torch
    if not torch.cuda.is_available():
        pytest.skip("Door-gap geometry requires CUDA")
    from gr00t.rl.auto_open.gap_clearance import GapSection, polygon_segments
    from gr00t.rl.auto_open.gap_clearance_gpu import GapClearanceGPU
    from gr00t.rl.auto_open.gap_clearance_scene import runtime_clearance
    panel = polygon_segments([[0, 0], [.04, 0], [.04, .9], [0, .9]])
    frame = polygon_segments([[0, .93], [.04, .93], [.04, 1.1], [0, 1.1]])
    backend = GapClearanceGPU([GapSection((panel,), (frame,), width_m=.9, thickness_m=.04)])
    fsm = SimpleNamespace(gap_clearance=backend,
                          hinge_axis_sign=torch.tensor([-1.], device=backend.device))
    rows = torch.zeros(1, dtype=torch.long, device=backend.device)
    collector = object.__new__(AutoOpenStandardEpisodeCollector)
    collector._pending, collector.capture_images = None, False
    collector.states, collector.timing = [], defaultdict(float)
    collector._snapshot_state = lambda state: {"packed_state": np.zeros(58)}
    recorded = []
    collector._append_state_audit = lambda *args: recorded.append(args[-1])
    for angle in (0., .03, .1, .2):
        measured = runtime_clearance(fsm, rows, torch.tensor([angle], device=backend.device)).item()
        collector.capture_before_step(None, np.zeros(25), door_gap_m=measured,
                                      stage_name="OPEN_DOOR_WITH_HANDLE", begin_contact_tick=False)
        assert recorded[-1] == measured
        collector._pending = None
    assert recorded[0] == 0.  # Closed-door cap applies even with authored jamb clearance.


@pytest.mark.parametrize("gap", [float("nan"), float("inf"), -.01])
def test_collector_rejects_invalid_shared_gpu_measurement(gap):
    collector = object.__new__(AutoOpenStandardEpisodeCollector)
    with pytest.raises(ValueError, match="Missing or invalid"):
        collector.capture_before_step(None, np.zeros(25), door_gap_m=gap)


def test_boundary_validator_quarantines_missing_approach_stop():
    frames = 100
    base = np.zeros((frames, 3), dtype=np.float32)
    base[0:30, 0] = 0.2
    inactive = np.ones(frames, dtype=bool)
    inactive[40:60] = False
    result = derive_stage_boundaries(
        autoopen_stages=_fsm_stage_names(frames, 40, 60),
        base_commands=base,
        arm_teleop_inactive=inactive,
        arm_reset=np.zeros(frames, dtype=bool),
        gripper_targets=np.zeros(frames),
        terminal_robot_clear=np.ones(frames, dtype=bool),
    )
    assert "approach_missing_25_frame_stop" in result.quarantine_reasons


def test_stage2_base_motion_is_rejected_without_moving_the_fsm_boundary():
    frames = 145
    base = np.zeros((frames, 3), dtype=np.float32)
    base[10:40, 0] = 0.2
    base[75:80, 1] = 0.15
    base[90:95, 0] = 0.2

    result = derive_stage_boundaries(
        autoopen_stages=_fsm_stage_names(frames, 65, 90),
        base_commands=base,
        arm_teleop_inactive=np.ones(frames, dtype=bool),
        arm_reset=np.zeros(frames, dtype=bool),
        gripper_targets=np.zeros(frames),
        terminal_robot_clear=np.arange(frames) >= 90,
    )

    assert "base_moved_during_handle_press" in result.quarantine_reasons
    assert result.boundaries["handle_press"].stop_frame == 90
    assert result.boundaries["traversal"].start_frame == 90


def test_short_round_trip_audit_detects_a_jump_returning_within_100ms():
    values = np.zeros((12, 2), dtype=np.float32)
    values[:, 1] = -0.2
    values[4:6, 1] = 0.2
    events = _short_round_trips(
        values,
        jump_threshold=0.15,
        return_tolerance=0.03,
        require_sign_reversal=True,
    )
    assert events == [{"frame": 4, "return_frame": 6, "component": 1, "jump": pytest.approx(0.4)}]


def test_arm_round_trip_audit_does_not_flag_sustained_motion_then_retraction():
    values = np.asarray(
        (0.0, -0.043, -0.093, -0.149, -0.212, -0.281, -0.270, -0.261, -0.240, -0.213),
        dtype=np.float32,
    )

    events = _short_round_trips(
        values,
        jump_threshold=0.05,
        return_tolerance=0.015,
        require_isolated_jump=True,
    )

    assert events == []


def test_contact_classifier_rejects_non_foot_ground_contact():
    episode = EpisodeData(
        episode_index=0,
        seed=1700,
        observation_state=np.zeros((10, 58), dtype=np.float32),
        action=np.zeros((10, 25), dtype=np.float32),
        images={},
        raw_audit={},
        raw_contacts=(
            {
                "frame_index": 5,
                "body_a_path": "/World/envs/env_0/Robot/FR_calf",
                "body_b_path": "/World/ground/terrain/GroundPlane/CollisionPlane",
                "max_contact_force": 812.9,
                "max_normal_impulse": 4.0,
                "max_penetration_depth": 0.0,
            },
        ),
    )
    summary = _contact_acceptance_summary(
        episode, np.full(10, "PASS_THROUGH_DOORWAY", dtype=object)
    )
    assert len(summary["abnormal"]) == 1
    assert summary["abnormal"][0]["reason"] == "non_foot_robot_ground_contact"


@pytest.mark.parametrize("stage", ["APPROACH_HANDLE", "PRESS_HANDLE", "OPEN_DOOR_WITH_HANDLE", "RESET_HANDLE", "RELEASE_HANDLE", "INSERT_INTO_DOOR_GAP", "PRY_DOOR_OPEN", "STOW_ARM_AFTER_PULL", "PASS_THROUGH_DOORWAY"])
@pytest.mark.parametrize("penetration", [0.002, 0.004])
def test_shared_panel_contact_uses_existing_panel_penetration_limit(stage, penetration):
    episode = EpisodeData(
        episode_index=0,
        seed=1700,
        observation_state=np.zeros((1, 58), dtype=np.float32),
        action=np.zeros((1, 25), dtype=np.float32),
        images={},
        raw_audit={},
        raw_contacts=(
            {
                "frame_index": 0,
                "body_a_path": "/World/envs/env_0/Robot/gripperMover",
                "body_b_path": "/World/envs/env_0/door_left/door_panel",
                "max_contact_force": 50.0,
                "max_normal_impulse": 0.2,
                "max_penetration_depth": penetration,
            },
        ),
    )
    summary = _contact_acceptance_summary(episode, np.array([stage], dtype=object))
    assert not summary["abnormal"]
    assert summary["class_maxima"]["gripper_panel"]["rows"] == 1
    assert bool(summary["penetration_violations"]) == (penetration > 0.003)


def test_push_to_through_inherits_only_the_contact_until_first_separation():
    from types import SimpleNamespace

    def contact(frame, body="gripperMover", penetration=0.001):
        return {"frame_index": frame, "body_a_path": f"/World/Robot/{body}",
                "body_b_path": "/World/door/door_panel", "max_contact_force": 30.,
                "max_normal_impulse": 0.15, "max_penetration_depth": penetration}

    episode = SimpleNamespace(
        raw_audit={"arm_reset_dispatched": [False, True, True, True, True]},
        raw_contacts=[contact(0), contact(1), contact(2, "link06", 0.004), contact(4)],
    )
    stages = np.array(["PUSH_PANEL_OPEN"] + ["PASS_THROUGH_DOORWAY"] * 4)
    summary = _contact_acceptance_summary(episode, stages)
    assert [r["frame"] for r in summary["push_to_through_release_contacts"]] == [1, 2]
    assert not summary["abnormal"]
    assert [r["frame"] for r in summary["penetration_violations"]] == [2]


@pytest.mark.parametrize("prior_contact,prior_stage,reset", [
    (False, "PUSH_PANEL_OPEN", True),
    (True, "STOW_ARM_AFTER_PUSH", True),
    (True, "PUSH_PANEL_OPEN", False),
])
def test_through_contact_diagnostics_require_push_continuity_and_stowing(prior_contact, prior_stage, reset):
    from types import SimpleNamespace

    def contact(frame):
        return {"frame_index": frame, "body_a_path": "/World/Robot/link06",
                "body_b_path": "/World/door/door_panel", "max_contact_force": 30.,
                "max_normal_impulse": .15, "max_penetration_depth": .001}

    episode = SimpleNamespace(raw_audit={"arm_reset_dispatched": [False, reset]},
                              raw_contacts=([contact(0)] if prior_contact else []) + [contact(1)])
    summary = _contact_acceptance_summary(episode, np.array([prior_stage, "PASS_THROUGH_DOORWAY"]))
    assert not summary["push_to_through_release_contacts"]
    assert not summary["abnormal"]


@pytest.mark.parametrize("body", ["link06", "gripperMover"])
def test_handle_stow_grace_is_one_second_and_keeps_penetration_limit(body):
    from types import SimpleNamespace

    def contact(frame, penetration=.001, robot_body=body):
        return {"frame_index": frame, "body_a_path": f"/World/Robot/{robot_body}",
                "body_b_path": "/World/door/door_handle", "max_contact_force": 4.,
                "max_normal_impulse": .02, "max_penetration_depth": penetration}

    stages = np.array(["RELEASE_HANDLE"] + ["STOW_ARM_AND_CLOSE_GRIPPER"] * 52
                      + ["STOW_ARM_AFTER_PULL", "STOW_ARM_AND_CLOSE_GRIPPER"])
    episode = SimpleNamespace(raw_audit={}, raw_contacts=[
        contact(1), contact(20, .004), contact(50), contact(51), contact(52),
        contact(53), contact(54), contact(2, robot_body="link04")])
    summary = _contact_acceptance_summary(episode, stages)
    # A gap in contact does not reset the timer; a new stage visit does.
    assert [r["frame"] for r in summary["handle_stow_grace_contacts"]] == [1, 20, 50, 54]
    assert [r["frame"] for r in summary["abnormal"]] == [51, 52, 53, 2]
    assert [r["frame"] for r in summary["penetration_violations"]] == [20]



def test_contact_aggregation_drops_zero_rows_and_merges_mirrors():
    rows = (
        ContactPairMaximum("/A", "/B", 0.2, 4.0, 0.001, (1, 2, 3), (1, 0, 0)),
        ContactPairMaximum("/B", "/A", 0.3, 3.0, 0.002, (4, 5, 6), (-1, 0, 0)),
        ContactPairMaximum("/C", "/D", 0.0, 0.0, 0.0, (0, 0, 0), (0, 0, 0)),
    )

    aggregated = aggregate_contact_pair_maxima(rows)

    assert len(aggregated) == 1
    assert (aggregated[0].body_a_path, aggregated[0].body_b_path) == ("/A", "/B")
    assert aggregated[0].max_normal_impulse == pytest.approx(0.3)
    assert aggregated[0].max_contact_force == pytest.approx(4.0)
    assert aggregated[0].max_penetration_depth == pytest.approx(0.002)
    assert aggregated[0].contact_point_world == (4.0, 5.0, 6.0)
    assert aggregated[0].contact_normal_world == (1.0, 0.0, 0.0)


def test_physical_validator_accepts_two_complete_gripper_cycles():
    frames = 145
    base = np.zeros((frames, 3), dtype=np.float32)
    base[10:40, 0] = 0.2
    base[90:95, 0] = 0.2
    inactive = np.ones(frames, dtype=bool)
    inactive[65:90] = False
    gripper = np.zeros(frames, dtype=np.float32)
    gripper[68:72] = -math.pi / 3
    gripper[72:78] = 0.0
    gripper[78:84] = -math.pi / 3
    robot_clear = np.zeros(frames, dtype=bool)
    robot_clear[90:] = True
    boundary = derive_stage_boundaries(
        autoopen_stages=_fsm_stage_names(frames, 65, 90),
        base_commands=base,
        arm_teleop_inactive=inactive,
        arm_reset=np.zeros(frames, dtype=bool),
        gripper_targets=gripper,
        terminal_robot_clear=robot_clear,
    )
    action = np.zeros((frames, 25), dtype=np.float32)
    action[:, :3] = base
    action[:, 3] = inactive
    action[:, 14] = gripper
    audit = {
        "doorway_projection_gap_m": np.full(frames, 0.10),
        "sim_time_ns": np.arange(frames, dtype=np.int64) * 20_000_000,
        "base_image_capture_time_ns": np.arange(frames, dtype=np.int64) * 20_000_000,
        "wrist_image_capture_time_ns": np.arange(frames, dtype=np.int64) * 20_000_000,
        "handle_position": np.full(frames, math.radians(25.0)),
        "door_edge_gap_m": np.full(frames, 0.03),
        "arm_joint_position": np.zeros((frames, 6), dtype=np.float32),
        "arm_joint_velocity": np.zeros((frames, 6), dtype=np.float32),
        "root_linear_velocity_world": np.zeros((frames, 3), dtype=np.float32),
        "root_angular_velocity_world": np.zeros((frames, 3), dtype=np.float32),
        "door_hinge_velocity": np.zeros(frames, dtype=np.float32),
        "gripper_feedback": np.zeros(frames, dtype=np.float32),
        "gripper_target_dispatched": gripper.copy(),
        "gripper_actuator_target": gripper.copy(),
        "arm_joint_target_dispatched": np.zeros((frames, 6), dtype=np.float32),
        "robot_clear_of_door": robot_clear,
    }
    stages = np.full(frames, "PASS_THROUGH_DOORWAY", dtype=object)
    stages[:65] = "APPROACH_HANDLE"
    stages[65:78] = "GRASP_HANDLE"
    stages[78:84] = "RELEASE_HANDLE"
    stages[84:90] = "STOW_ARM_AND_CLOSE_GRIPPER"
    audit["autoopen_stage"] = stages
    raw_contacts = (
        {
            "frame_index": 74,
            "body_a_path": "/World/envs/env_0/Robot/link06",
            "body_b_path": "/World/envs/env_0/door/door_handle",
            "max_contact_force": 4.0,
            "max_normal_impulse": 0.08,
        },
        {
            "frame_index": 74,
            "body_a_path": "/World/envs/env_0/Robot/gripperMover",
            "body_b_path": "/World/envs/env_0/door/door_handle",
            "max_contact_force": 3.0,
            "max_normal_impulse": 0.06,
        },
    )
    episode = EpisodeData(
        episode_index=0,
        seed=1700,
        observation_state=np.zeros((frames, 58), dtype=np.float32),
        action=action,
        images={},
        raw_audit=audit,
        raw_contacts=raw_contacts,
        event_frames={"handle_unlocked": 70, "door_gap_20mm": 77, "robot_clear": 90},
    )
    assert _physical_acceptance_reasons(episode, boundary) == []
    published = audit["gripper_target_dispatched"]
    original_published = published.copy()
    published[72:78] = np.arange(-5, 1) * 0.016
    assert _physical_acceptance_reasons(episode, boundary) == []
    published[74] = published[73] - 0.01
    assert "grasp_high_level_target_reopening" in _physical_acceptance_reasons(episode, boundary)
    for invalid_target in (0.01, float("nan")):
        published[74] = invalid_target
        assert "invalid_grasp_closing_target" in _physical_acceptance_reasons(episode, boundary)
    published[:] = original_published
    published[72:78] = np.minimum(-0.05519832 + 0.016 * np.arange(6), 0.0)
    stages[74:78] = "PRESS_HANDLE"
    assert _physical_acceptance_reasons(episode, boundary) == []
    stages[74:78] = "GRASP_HANDLE"
    published[:] = original_published
    for hold_stage in ("PRESS_HANDLE", "OPEN_DOOR_WITH_HANDLE"):
        stages[77] = hold_stage
        published[77] = -0.02
        assert "grasp_hold_high_level_target_not_zero" in _physical_acceptance_reasons(episode, boundary)
    stages[77] = "GRASP_HANDLE"
    published[:] = original_published
    # Recorded passage transitions may use a smaller projection margin.
    for variant in ("push", "pull"):
        episode.task = {"kind": "door_open", "variant": variant}
        audit["doorway_projection_gap_m"][89] = .02
        assert _physical_acceptance_reasons(episode, boundary) == []
    audit["doorway_projection_gap_m"][89] = .10
    metrics = _episode_acceptance_metrics(episode, boundary, [])
    assert metrics["physical_result"]["max_door_gap_before_release_m"] == pytest.approx(0.03)
    assert metrics["physical_result"]["door_gap_at_stage2_end_m"] == pytest.approx(0.03)
    assert metrics["physical_result"]["max_door_gap_episode_m"] == pytest.approx(0.03)
    assert metrics["contacts"]["unique_frame_pair_rows"] == 2

    inconsistent_audit = dict(audit)
    inconsistent_audit["arm_joint_position"] = np.zeros((frames, 6), dtype=np.float32)
    inconsistent_audit["arm_joint_position"][80:, 2] = 0.1
    inconsistent_episode = EpisodeData(
        **{**episode.__dict__, "raw_audit": inconsistent_audit}
    )
    assert any(
        reason.startswith("arm_velocity_position_inconsistent")
        for reason in _physical_acceptance_reasons(inconsistent_episode, boundary)
    )

    zero_contact_episode = EpisodeData(
        **{
            **episode.__dict__,
            "raw_contacts": tuple(
                {**row, "max_contact_force": 0.0, "max_normal_impulse": 0.0} for row in raw_contacts
            ),
        }
    )
    assert any(
        reason.startswith("missing_nonzero_handle_contact_evidence")
        for reason in _physical_acceptance_reasons(zero_contact_episode, boundary)
    )

    moving_audit = dict(audit)
    moving_audit["root_linear_velocity_world"] = np.zeros((frames, 3), dtype=np.float32)
    moving_audit["root_linear_velocity_world"][-50:, 0] = 0.08
    moving_episode = EpisodeData(**{**episode.__dict__, "raw_audit": moving_audit})
    assert "terminal_base_linear_velocity_not_stable" in _physical_acceptance_reasons(
        moving_episode, boundary
    )

    nonzero_terminal_action = action.copy()
    nonzero_terminal_action[-50:, 1] = 0.01
    nonzero_terminal_episode = EpisodeData(
        **{**episode.__dict__, "action": nonzero_terminal_action}
    )
    assert "terminal_base_command_not_zero" in _physical_acceptance_reasons(
        nonzero_terminal_episode, boundary
    )

    episode.action[68:72, 14] = -0.785
    episode.action[78:84, 14] = -0.03
    assert _physical_acceptance_reasons(episode, boundary) == []
    metrics = _episode_acceptance_metrics(episode, boundary, [])
    assert metrics["physical_result"]["max_door_gap_before_release_m"] == pytest.approx(0.03)
    episode.event_frames["door_gap_20mm"] = 78
    assert "gripper_released_before_20mm_door_gap" in _physical_acceptance_reasons(episode, boundary)
    episode.event_frames["door_gap_20mm"] = 77
    episode.action[72:78, 14] = -0.01
    assert "invalid_gripper_closed_open_grasp_open_closed_sequence" in (
        _physical_acceptance_reasons(episode, boundary)
    )


def test_standard_shard_aggregation_writes_machine_and_chinese_reports(tmp_path):
    root = tmp_path / "dataset"
    report = {
        "schema_version": "b2_z1_sim_door_v1",
        "total_episodes": 1,
        "accepted_episodes": 1,
        "quarantined_episodes": 0,
        "quarantine": [],
        "exceptions": [],
        "episodes": [
            {
                "seed": 1700,
                "accepted": True,
                "frames": 100,
                "stage_duration_s": {"approach": 1.0},
                "control": {"stage2_entry_q5_target_step_rad": 0.02},
                "contacts": {"nonzero_handle_unique_frame_pair_rows": 20},
                "terminal_actual": {"window_frames": 50},
                "reasons": [],
            }
        ],
    }
    path = root / "shards/episode-seed1700/meta/acceptance_report.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(report))

    aggregate = aggregate_standard_shards(
        root,
        [1700],
        camera_mount_position_noise_m=0.02,
        camera_mount_rotation_noise_deg=15.0,
        collection_wall_time_s=123,
    )

    assert aggregate["accepted_episodes"] == 1
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["collection_wall_time_s"] == 123
    assert manifest["acceptance_report"] == "acceptance_report.json"
    assert (root / "DATASET_ACCEPTANCE_SUMMARY_ZH.md").is_file()


def test_camera_calibration_covers_renderer_config_and_saved_pixel_transform(tmp_path):
    writer = DatasetWriter(
        tmp_path,
        camera_calibration={"cameras": []},
        simulation_provenance={"camera_calibration_id": "abc123"},
    )

    assert writer.camera_calibration["renderer_runtime_camera_config_id"] == "abc123"
    assert writer.simulation_provenance["renderer_runtime_camera_config_id"] == ("abc123")
    base_transform = writer.camera_calibration["dataset_image_transforms"][
        "observation.images.base_0_rgb"
    ]
    assert base_transform["operation"] == "rot90_counterclockwise"
    assert base_transform["source_shape_hwc"] == [480, 640, 3]
    assert base_transform["dataset_shape_hwc"] == [640, 480, 3]
    assert base_transform["source_to_dataset_pixel_homography"] == [
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 639.0],
        [0.0, 0.0, 1.0],
    ]
    assert len(writer.camera_calibration["calibration_id"]) == 64
    assert (
        writer.simulation_provenance["camera_calibration_id"]
        == (writer.camera_calibration["calibration_id"])
    )
    assert writer.camera_calibration["calibration_id_source"] == (
        "sha256_of_effective_renderer_config_and_dataset_pixel_transforms"
    )


def test_zero_frame_planning_failure_is_exported_without_fabricated_actions(tmp_path):
    episode = EpisodeData(
        episode_index=0, seed=42,
        observation_state=np.zeros((0, 58), dtype=np.float32),
        action=np.zeros((0, 25), dtype=np.float32), images={}, raw_audit={},
        acceptance_reasons=('autoopen_failure:APPROACH_HANDLE:no_collision_free_route',),
        provenance={'images_enabled': False},
    )
    writer = DatasetWriter(tmp_path, camera_calibration={'audit_only': True},
                                   simulation_provenance={})
    writer.write_episode(episode)
    writer.finalize()
    saved = json.loads((tmp_path/'meta'/'acceptance_report.json').read_text())
    assert not saved['episodes'][0]['accepted']
    assert saved['episodes'][0]['frames'] == 0
    assert not list(tmp_path.glob('data/**/*.parquet'))


@pytest.mark.parametrize('body,allowed', [('FL_foot', True), ('FR_foot', True),
    ('RL_foot', True), ('RR_foot', True), ('RR_calf', False),
    ('base_link', False), ('link04', False)])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('ground', [False, True])
def test_shared_door_frame_contact_allows_only_feet(body, allowed, reverse, ground):
    from types import SimpleNamespace
    robot = '/World/envs/env_0/Robot/' + body
    frame = '/World/envs/env_0/VlnverseScene/InteractiveDoors/Door_a/source_frame/native_cad/source_0017'
    if ground:
        frame = '/World/ground/terrain/GroundPlane/CollisionPlane'
    a, b = (frame, robot) if reverse else (robot, frame)
    row = dict(frame_index=0, body_a_path=a, body_b_path=b,
               max_contact_force=50., max_normal_impulse=.25, max_penetration_depth=.001)
    episode = SimpleNamespace(raw_contacts=[row], raw_audit={})
    summary = _contact_acceptance_summary(episode, np.array(['PASS_THROUGH_DOORWAY']))
    assert (not summary['abnormal']) == allowed
    if allowed:
        assert summary['class_maxima']['foot_ground']['rows'] == 1
        row['max_penetration_depth'] = .02
        summary = _contact_acceptance_summary(episode, np.array(['PASS_THROUGH_DOORWAY']))
        assert not summary['penetration_violations']
        assert summary['class_maxima']['foot_ground']['max_penetration_m'] == .02
        assert summary['penetration_limits_m']['foot_ground'] is None
