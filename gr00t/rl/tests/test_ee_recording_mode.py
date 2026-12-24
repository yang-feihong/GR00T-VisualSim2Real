"""Dataset frame selection must never change physical commands or joint state."""


from gr00t.rl.data_collection.episode import EpisodeData
import json

import numpy as np
import pytest
import torch

from gr00t.rl.data_collection.schema import DEFAULT_EE_RECORDING_MODE, dataset_tool_pose_from_gripper_pose, dataset_tool_quaternion_from_gripper_quaternion, dataset_tool_rotation, ee_recording_metadata, read_ee_recording_mode, validate_ee_recording_mode
from gr00t.rl.data_collection.dataset import DatasetWriter
from gr00t.rl.data_collection.dataset_review import aggregate_standard_shards


def test_physical_is_default_but_unmarked_historical_data_is_legacy():
    assert DEFAULT_EE_RECORDING_MODE == "physical"
    assert read_ee_recording_mode({}) == "legacy"
    position = np.asarray([.4, .2, .8])
    rotation = np.eye(3)
    p, r = dataset_tool_pose_from_gripper_pose(position, rotation)
    np.testing.assert_array_equal(p, position)
    np.testing.assert_array_equal(r, rotation)
    np.testing.assert_array_equal(
        dataset_tool_quaternion_from_gripper_quaternion([1, 0, 0, 0]), [1, 0, 0, 0]
    )


@pytest.mark.parametrize("mode", ["legacy", "physical"])
def test_rotation_matrix_and_quaternion_agree(mode):
    from gr00t.rl.data_collection.schema import quaternion_wxyz_to_matrix

    q = np.asarray([.8, .1, -.2, .4])
    q /= np.linalg.norm(q)
    rotation = quaternion_wxyz_to_matrix(q)
    p, actual = dataset_tool_pose_from_gripper_pose([1, 2, 3], rotation, ee_recording_mode=mode)
    converted = dataset_tool_quaternion_from_gripper_quaternion(q, ee_recording_mode=mode)
    np.testing.assert_allclose(quaternion_wxyz_to_matrix(converted), actual, atol=1e-12)
    np.testing.assert_array_equal(p, [1, 2, 3])
    expected = rotation if mode == "physical" else rotation @ np.asarray(
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    )
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
)])
@pytest.mark.parametrize("mode", ["legacy", "physical"])
def test_batched_rotation_stays_on_device(device, mode):
    rotation = torch.eye(3, device=device).expand(8, -1, -1).clone()
    result = dataset_tool_rotation(rotation, ee_recording_mode=mode)
    assert result.device == rotation.device and result.dtype == rotation.dtype
    expected = np.eye(3) if mode == "physical" else np.asarray([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    np.testing.assert_array_equal(result.cpu().numpy(), np.broadcast_to(expected, (8, 3, 3)))
    torch.testing.assert_close(rotation, torch.eye(3, device=device).expand_as(rotation))


@pytest.mark.parametrize("mode", ["", "Physical", "typo", None])
def test_invalid_modes_fail_explicitly(mode):
    with pytest.raises(ValueError, match="ee_recording_mode"):
        validate_ee_recording_mode(mode)


@pytest.mark.parametrize("mode", ["legacy", "physical"])
def test_writer_labels_dataset_info_provenance_and_report(tmp_path, mode):
    writer = DatasetWriter(
        tmp_path, camera_calibration={},
        simulation_provenance={"camera_mode": "none", **ee_recording_metadata(mode)},
    )
    writer.finalize()
    for name in ("info", "simulation_provenance", "acceptance_report"):
        data = json.loads((tmp_path / f"meta/{name}.json").read_text())
        assert data["ee_recording_mode"] == mode
        assert data["ee_frame"]["local_x_rotation_from_urdf_deg"] == (90 if mode == "legacy" else 0)
    assert mode in (tmp_path / "DATASET_ACCEPTANCE_SUMMARY_ZH.md").read_text()


def _write_report(root, seed, mode):
    report = {
        "schema_version": "b2_z1_sim_door_v1", "total_episodes": 1,
        "accepted_episodes": 0, "quarantined_episodes": 1,
        "episodes": [{"seed": seed, "accepted": False, "frames": 0, "reasons": ["test"]}],
    }
    if mode is not None:
        report.update(ee_recording_metadata(mode))
    path = root / f"shards/episode-seed{seed}/meta/acceptance_report.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(report))


@pytest.mark.parametrize("mode", ["legacy", "physical", None])
def test_aggregation_labels_modes_and_reads_historical_reports(tmp_path, mode):
    _write_report(tmp_path, 1, mode)
    result = aggregate_standard_shards(
        tmp_path, [1], camera_mount_position_noise_m=0,
        camera_mount_rotation_noise_deg=0, collection_wall_time_s=1,
    )
    assert result["ee_recording_mode"] == (mode or "legacy")
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["ee_recording_mode"] == (mode or "legacy")


def test_aggregation_rejects_mixed_modes(tmp_path):
    _write_report(tmp_path, 1, "physical")
    _write_report(tmp_path, 2, "legacy")
    with pytest.raises(ValueError, match="mixed.*ee_recording_mode"):
        aggregate_standard_shards(
            tmp_path, [1, 2], camera_mount_position_noise_m=0,
            camera_mount_rotation_noise_deg=0, collection_wall_time_s=1,
        )


def test_writer_rejects_episode_from_other_frame_before_writing(tmp_path):
    writer = DatasetWriter(
        tmp_path, camera_calibration={}, simulation_provenance={"camera_mode": "none"},
    )
    episode = EpisodeData(
        episode_index=0, seed=1, observation_state=np.zeros((0, 58)),
        action=np.zeros((0, 25)), images={}, raw_audit={},
        provenance=ee_recording_metadata("legacy"),
    )
    with pytest.raises(ValueError, match="mixed ee_recording_mode"):
        writer.write_episode(episode)


def test_physics_config_limits_only_gripper_to_one_rad_per_second():
    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / (
        "third_party/visual_wholebody_lowlevel/legged_gym/envs/base/legged_robot_config.py"
    )
    limits = [keyword.value for node in ast.walk(ast.parse(path.read_text()))
              if isinstance(node, ast.Call) for keyword in node.keywords
              if keyword.arg == "velocity_limit_sim" and isinstance(keyword.value, ast.Dict)]
    arm_limits = next(ast.literal_eval(node) for node in limits
                      if any(isinstance(k, ast.Constant) and k.value == "jointGripper" for k in node.keys))
    assert arm_limits == {"joint[1-6]": 20.0, "jointGripper": 1.0}


@pytest.mark.parametrize("source_mode", [None, "legacy", "physical"])
@pytest.mark.parametrize('dagger', [False, True])
@pytest.mark.parametrize('annotation_version', [None, 1])
def test_official_replay_inherits_source_frame_without_changing_tables(tmp_path, monkeypatch, source_mode, dagger, annotation_version):
    import ast
    import __future__
    from pathlib import Path
    from types import SimpleNamespace

    import pyarrow.parquet as pq

    source = Path(__file__).resolve().parents[1] / "auto_open/replay.py"
    function = next(node for node in ast.parse(source.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "_write_replayed_episode")
    seen = {}

    class Writer:
        def __init__(self, root, **kwargs):
            seen.update(kwargs)

        def write_episode(self, episode):
            seen["episode"] = episode
            return True

        def finalize(self):
            pass

    class Table(dict):
        def equals(self, other):
            return self is other

    state = np.arange(58, dtype=np.float32)[None]
    action = np.arange(25, dtype=np.float32)[None]
    tables = {"data": Table({"observation.state": state, "action": action}),
              "audit": Table(), "contacts": Table()}
    monkeypatch.setattr(pq, "read_table", lambda path: tables[
        "audit" if "raw_audit" in str(path) else "contacts" if "raw_contacts" in str(path) else "data"
    ])
    namespace = dict(Path=Path, np=np, json=json, DatasetWriter=Writer,
                     ALIGNMENT_VERSION='test-alignment', tables_equal_including_nan=lambda a,b:a is b,
                     EpisodeData=EpisodeData, _table_mapping=lambda x: x,
                     _contacts_from_table=lambda x: [], standard_simulation_provenance=lambda *a:
                     ee_recording_metadata("physical"))
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    args = SimpleNamespace(collection_camera_mode="dual", ee_recording_mode="physical",
                           camera_mount_randomizations={1: {}}, episode_camera_configs={1: {}},
                           dataset_dir=tmp_path, replay_alignment_validations={1: {'verified':True}})
    provenance = {} if source_mode is None else ee_recording_metadata(source_mode)
    if annotation_version is not None:
        provenance['control_source_annotation_version'] = annotation_version
    if dagger:
        from gr00t.rl.data_collection.door_acceptance import evaluate_door_episode
        provenance['dagger']={'control_source_file':'meta/dagger_control.jsonl'}
        path=tmp_path/'episodes/episode_000000/diagnostics.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({'dagger':{'control_sources':['model'],
            'terminal':{'door_open':True,'tail_clearance_m':.01}}}))
        path=tmp_path/'meta/dagger_control.jsonl';path.parent.mkdir()
        path.write_text('{"event":"control","source":"model"}\n')
    namespace["_write_replayed_episode"](
        args, None, 1, tmp_path, {}, tables, {"provenance": provenance}, {},
    )
    assert seen["simulation_provenance"]["ee_recording_mode"] == (source_mode or "legacy")
    assert seen["episode"].provenance["ee_recording_mode"] == (source_mode or "legacy")
    np.testing.assert_array_equal(seen["episode"].observation_state, state)
    np.testing.assert_array_equal(seen["episode"].action, action)
    if not dagger:
        if annotation_version is None:
            assert seen['episode'].diagnostics['control_sources'] == ['expert']
        else:
            # A new canonical shard with missing evidence must not be repaired
            # by inventing attribution during image-only replay.
            assert 'control_sources' not in seen['episode'].diagnostics
    if dagger:
        assert seen['acceptance'] is evaluate_door_episode
        assert seen['episode'].diagnostics['dagger']['control_sources']==['model']
        assert (tmp_path/'episode-seed1/meta/dagger_control.jsonl').read_bytes()==path.read_bytes()
        assert seen['episode'].provenance['trajectory_replay']['policy_invocations']==0
