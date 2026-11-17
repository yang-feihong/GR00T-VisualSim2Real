"""Cross-task contract, retry history, failure publication and reader integration."""
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from gr00t.rl.data_collection.episode import EpisodeData, EpisodeReader, EpisodeWriter
from gr00t.rl.data_collection.planning import PlanningJournal, record_search, record_trajectory


def episode(kind):
    return EpisodeData(
        episode_index=0, seed=12, observation_state=np.zeros((3, 58)),
        action=np.zeros((3, 25)), images={},
        task={"kind": kind, "variant": "external" if kind == "object_pick" else "push"},
        outcome={"execution_status": "finished", "task_success": None,
                 "requested_terminal_stage": "GRASP", "terminal_success": True},
        raw_audit={"frame_index": np.arange(3), "sim_time_ns": np.arange(3) * 20_000_000,
                   "task_stage": ["APPROACH", "GRASP", "APPROACH"],
                   "all_joint_position": np.zeros((3, 19)),
                   "empty_entities": np.zeros((3, 0, 13))},
    )


def test_replay_cameras_register_without_rewriting_canonical_payload(tmp_path):
    from gr00t.rl.data_collection.recording import StreamingVideoEncoder, file_sha256
    data = episode('object_pick')
    writer = EpisodeWriter(tmp_path)
    writer.write(data)
    before = EpisodeReader(tmp_path)
    hashes = {key: file_sha256(tmp_path/name) for key, name in before.manifest['files'].items()}
    videos = {}
    for key in ('base', 'wrist'):
        path = tmp_path/'videos'/key/'episode.mp4'
        encoder = StreamingVideoEncoder(path, (16,16,3))
        for frame in range(3):
            encoder.append(np.full((16,16,3), 30+frame, dtype=np.uint8))
        encoder.close()
        videos[key] = str(path.relative_to(tmp_path))
    timing = [{'frame_index': frame, 'camera': key, 'source_sim_time_ns': frame*20_000_000}
              for frame in range(3) for key in videos]
    writer.attach_replay_cameras(videos=videos, camera_shapes={k:(16,16,3) for k in videos},
                               camera_timing=timing, provenance={'camera_mode':'dual'})
    after = EpisodeReader(tmp_path)
    assert after.manifest['videos'] == videos
    assert after.manifest['episode_id'] == before.manifest['episode_id']
    assert after.provenance()['images_enabled'] is True
    assert json.loads((tmp_path/after.manifest['files']['camera_timing']).read_text()) == timing
    assert hashes == {key: file_sha256(tmp_path/after.manifest['files'][key]) for key in hashes}
    manifest = (after.directory/'manifest.json').read_bytes()
    with pytest.raises(ValueError, match='timing count'):
        writer.attach_replay_cameras(videos=videos, camera_shapes={k:(16,16,3) for k in videos},
                                   camera_timing=timing[:-1], provenance={})
    assert (after.directory/'manifest.json').read_bytes() == manifest


def test_tasks_use_identical_schema_and_keep_failed_attempts(tmp_path):
    journal = PlanningJournal()
    rows = torch.tensor([0, 1])
    candidates = torch.arange(12).reshape(2, 2, 3).float()
    for frame in (0, 2):
        with journal.decision(rows=rows, stage=torch.tensor([1, 1]), stage_names={1: "APPROACH"},
                              frame_index=frame, label="sample", inputs={"position": candidates[:, 0]}):
            record_search(parameters={"position_world_m": candidates},
                          checks={"clear": torch.tensor([[False, True], [False, False]])},
                          evaluated={"clear": torch.tensor([[True, True], [True, False]])},
                          selected_index=torch.tensor([1, -1]), scores={"cost": torch.ones(2, 2)},
                          policy="first_clear")
            record_trajectory(channels={"position_world_m": candidates}, lengths=torch.tensor([2, 1]),
                              accepted=torch.tensor([True, False]))
    candidates.fill_(-100)  # snapshots must not follow later device-buffer mutation
    histories = journal.episodes(2)
    assert len(histories[0]) == 2
    assert histories[1][0]["searches"][0]["selected_index"] == -1
    assert histories[0][0]["searches"][0]["parameters"]["position_world_m"][0, 0] == 0
    manifests = []
    for kind, row in (("object_pick", 0), ("door_open", 1)):
        data = episode(kind)
        data.planning = histories[row]
        EpisodeWriter(tmp_path / kind).write(data, reasons=["planned_stop"])
        reader = EpisodeReader(tmp_path / kind)
        manifests.append(reader.manifest)
        assert reader.table("states")["empty_entities"].shape == (3, 0, 13)
        assert reader.execution()["action"].shape == (3, 25)
        plans = reader.records("planning")
        assert [p["stage_instance_id"] for p in plans] == ["stage_0000", "stage_0002"]
        assert plans[0]["searches"][0]["evaluated"]["clear"].dtype == np.bool_
        assert reader.manifest["acceptance"]["accepted"] is False
        assert not (tmp_path / kind / "data").exists()
    assert set(manifests[0]) == set(manifests[1])
    assert set(manifests[0]["files"]) == set(manifests[1]["files"])


def test_failed_rewrite_cannot_leave_complete_manifest(tmp_path, monkeypatch):
    data = episode("object_pick")
    path = EpisodeWriter(tmp_path).write(data)
    old_id = json.loads(path.read_text())["episode_id"]
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr("gr00t.rl.data_collection.episode._write_raw_audit", fail)
    with pytest.raises(OSError):
        EpisodeWriter(tmp_path).write(data)
    assert json.loads(path.read_text())["episode_id"] == old_id
    with pytest.raises(ValueError, match="completely published"):
        EpisodeReader(tmp_path)


def test_control_record_round_trip_without_pt(tmp_path):
    from gr00t.rl.tests.test_pick_collection import dataset_record
    from gr00t.rl.pick.dataset import build_episode, load_control_record
    record = dataset_record()
    descriptor = {"seed": 1, "asset": {}, "target_semantics": {
        "object_category": "apple", "support_category": "table"}}
    data = build_episode(descriptor, record, {"success": True, "mode": "canonical",
                         "acceptance_diagnostics": {}}, {"accepted": True})
    EpisodeWriter(tmp_path / "dataset").write(data)
    (tmp_path / "summary.json").write_text(json.dumps({}))
    restored = load_control_record(tmp_path)
    for phase in ("pre", "post"):
        for key in ("root_states", "dof_pos", "dof_vel", "object_state", "distractor_states", "ee_pos", "ee_orn"):
            torch.testing.assert_close(restored[phase][key], record[phase][key])
    assert restored["stages"] == record["stages"]
    torch.testing.assert_close(restored["action"], record["action"])


@pytest.mark.parametrize("optional_key,absent_key", [
    ("object_state", "door_joint_position"),
    ("door_joint_position", "object_state"),
])
def test_shared_dispatch_records_input_and_filtered_failure_history(optional_key, absent_key):
    from enum import IntEnum
    from gr00t.rl.robot_control.stages import StagePlanningEvents
    class Stage(IntEnum):
        MOVE = 0
        FAILURE = 1
    class Planner(StagePlanningEvents):
        planning_events = {"move": "plan"}
        def __init__(self):
            self.controllers = [SimpleNamespace(), SimpleNamespace()]
            self.carry_diagnostics = []
        def plan(self, fsm, state, rows):
            assert state[absent_key] is None
            assert state[optional_key] is optional
            record_search(rows=rows[1:], parameters={"position_world_m": torch.zeros(1, 2, 3)},
                          checks={"clear": torch.tensor([[False, False]])},
                          selected_index=torch.tensor([-1]), policy="first_clear")
            self.carry_diagnostics.append((rows.clone(), "validation", torch.tensor([True, False]),
                                           {"position_error_m": torch.tensor([0., .1])}))
    planner = Planner()
    fsm = SimpleNamespace(Stage=Stage, stage=torch.zeros(2, dtype=torch.long), recording_frame=4)
    roots = torch.arange(26).reshape(2, 13).float()
    optional = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    distractors = torch.arange(52, dtype=torch.float64).reshape(2, 2, 13)
    planner.plan_events(fsm, {"root_states": roots, "distractor_states": distractors,
                              optional_key: optional, absent_key: None},
                        {"move": torch.tensor([0, 1])})
    roots.fill_(-1)
    distractors.fill_(-1)
    planner.finish_recording()
    assert not planner.controllers[0].planning_records[0]["searches"]
    record = planner.controllers[1].planning_records[0]
    assert record["inputs"]["root_states"][0] == 13
    assert absent_key not in record["inputs"]
    np.testing.assert_array_equal(record["inputs"][optional_key], [3., 4., 5.])
    assert record["inputs"][optional_key].dtype == np.float64
    np.testing.assert_array_equal(record["inputs"]["distractor_states"],
                                  np.arange(26, 52).reshape(2, 13))
    assert record["inputs"]["distractor_states"].dtype == np.float64
    assert record["searches"][0]["selected_index"] == -1
    assert record["diagnostics"][0]["values"]["accepted"] is False


def test_door_core_post_state_requires_no_debug_switch():
    from collections import defaultdict
    from gr00t.rl.data_collection.auto_open_collector import AutoOpenStandardEpisodeCollector
    collector = AutoOpenStandardEpisodeCollector.__new__(AutoOpenStandardEpisodeCollector)
    collector.audit = defaultdict(list)
    collector.gripper_index = 18
    collector.controller = SimpleNamespace(hinge_idx=0, handle_joint_idx=1, latch_joint_idx=2)
    state = {"root_states": np.arange(13)[None].astype(float),
             "dof_pos": np.arange(19)[None].astype(float), "dof_vel": np.zeros((1, 19)),
             "ee_pos": np.array([[1., 2., 3.]]), "ee_orn": np.array([[1., 0., 0., 0.]]),
             "door_joint_position": np.array([[.1, .2, .3]]), "door_joint_velocity": np.zeros((1, 3))}
    collector._append_post_state_audit(state, 7)
    assert collector.audit["post_state_frame_index"] == [7]
    np.testing.assert_array_equal(collector.audit["post_all_joint_position"][0], state["dof_pos"][0])
    np.testing.assert_array_equal(collector.audit["post_gripper_ee_pose_world_xyzw"][0], [1., 2., 3., 0., 0., 0., 1.])


@pytest.mark.parametrize('rejected_frames', [0, 3])
def test_aggregation_ignores_version_only_for_empty_rejection(tmp_path, rejected_frames):
    from gr00t.rl.data_collection.dataset_review import aggregate_standard_shards
    from gr00t.rl.data_collection.ee_commands import ACTION_SEMANTICS_VERSION, LEGACY_ACTION_SEMANTICS_VERSION
    from gr00t.rl.data_collection.schema import SCHEMA_VERSION
    for seed, frames, accepted, version in ((0, rejected_frames, False, LEGACY_ACTION_SEMANTICS_VERSION),
                                             (1, 3, True, ACTION_SEMANTICS_VERSION)):
        report = dict(schema_version=SCHEMA_VERSION, action_semantics_version=version,
                      ee_recording_mode='physical', total_episodes=1, accepted_episodes=int(accepted),
                      quarantined_episodes=int(not accepted), quarantine=[], exceptions=[],
                      episodes=[dict(seed=seed, frames=frames, accepted=accepted, stage_duration_s={},
                                     reasons=[] if accepted else ['planning_failed'])])
        path = tmp_path / f'shards/episode-seed{seed}/meta/acceptance_report.json'
        path.parent.mkdir(parents=True);path.write_text(json.dumps(report))
    kwargs = dict(camera_mount_position_noise_m=0, camera_mount_rotation_noise_deg=0, collection_wall_time_s=1)
    if rejected_frames:
        with pytest.raises(ValueError, match='mixed action_semantics_version'):
            aggregate_standard_shards(tmp_path, [0, 1], **kwargs)
    else:
        result = aggregate_standard_shards(tmp_path, [0, 1], **kwargs)
        assert result['action_semantics_version'] == ACTION_SEMANTICS_VERSION
        assert result['accepted_episodes'] == 1
        assert len(result['episodes']) == 2
        assert result['episodes'][0]['reasons'] == ['planning_failed']
