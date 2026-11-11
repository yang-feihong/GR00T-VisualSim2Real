"""Commands must be current without duplicating physical observations in history."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gr00t.rl.data_collection.timing import camera_frame_timing


ROOT = Path(__file__).resolve().parents[1]
LOWLEVEL = ROOT / "third_party/visual_wholebody_lowlevel/legged_gym"


def load_method(path, name, namespace=None):
    tree = ast.parse(path.read_text())
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == name)
    scope = {"torch": torch, **(namespace or {})}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 str(path), "exec"), scope)
    return scope[name]


@pytest.mark.parametrize("contacts,mask", [(False, False), (True, False), (True, True)])
def test_policy_commands_refresh_without_advancing_or_rewriting_past_history(contacts, mask):
    method = load_method(LOWLEVEL / "envs/base/legged_robot.py", "refresh_policy_command_observation")
    history = torch.arange(2 * 4 * 80, dtype=torch.float32).reshape(2, 4, 80)
    previous = history.clone()
    observations = torch.zeros(2, 400)
    before = observations.clone()
    updates = []
    env = SimpleNamespace(
        teleop_mode=True,
        cfg=SimpleNamespace(env=SimpleNamespace(ee_goal_obs_mode="command", observe_foot_contacts=contacts),
                            control=SimpleNamespace(clip_observations=100)),
        commands=torch.full((2, 3), 2.), commands_scale=torch.tensor([1., 2., 3.]),
        curr_ee_goal_cart=torch.full((2, 3), 5.),
        _ee_goal_orientation_dummy=torch.zeros(2, 3),
        _proprio_buf=torch.zeros(2, 80), obs_history_buf=history,
        _update_curr_ee_goal=lambda **kwargs: updates.append(kwargs),
        _get_policy_ee_goal_local_cart=lambda x: x,
        _observe_goal_height_reference_mask=lambda: mask,
        _get_policy_trunk_follow_mask=lambda: torch.tensor([True, False]),
    )
    method(env, observations)
    offset = 53 + (4 if contacts else 0)
    end = offset + 9 + int(mask)
    assert updates == [{"refresh_base_yaw": True}]
    assert torch.equal(observations[:, offset:offset+3], torch.tensor([[2., 4., 6.]]).expand(2, -1))
    assert torch.all(observations[:, offset+3:offset+6] == 5)
    assert torch.equal(history[:, :-1], previous[:, :-1])
    assert torch.equal(observations[:, end:], before[:, end:])
    assert torch.equal(history[:, -1, offset:end], observations[:, offset:end])


def test_both_runner_entries_refresh_before_policy_and_trace():
    path = LOWLEVEL / "scripts/manip_loco_interface.py"
    tree = ast.parse(path.read_text())
    for name in ("step", "step_once"):
        method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
        text = ast.unparse(method)
        assert text.index("refresh_policy_command_observation") < text.index("_policy_actions")
        if name == "step_once":
            assert text.index("refresh_policy_command_observation") < text.index("policy_observation =")


def test_camera_timestamps_are_measured_and_separate_from_replayed_source_time():
    path = LOWLEVEL / "scripts/rgb_camera_debug.py"
    spec = importlib.util.spec_from_file_location("timed_camera", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manager = module.SimRgbCameraManager.__new__(module.SimRgbCameraManager)
    manager._record_capture_timing([0], {0: {"base": [], "wrist": []}},
                                   module.time.time_ns(), module.time.monotonic_ns())
    streams = {name: {"key": name + "_image"} for name in ("base", "wrist")}
    rows = camera_frame_timing(manager, 0, 7, 140_000_000, streams)
    assert len(rows) == 2
    for row in rows:
        assert row["source_sim_time_ns"] == 140_000_000
        assert row["readback_end_monotonic_ns"] >= row["render_start_monotonic_ns"]
        assert row["render_start_unix_ns"] > 1_000_000_000_000_000_000
    with pytest.raises(RuntimeError, match="Missing measured"):
        camera_frame_timing(manager, 1, 0, 0, streams)


def test_contact_intervals_survive_parquet_serialization(tmp_path):
    import pyarrow.parquet as pq
    from gr00t.rl.data_collection.auto_open_writer import _write_raw_contacts

    path = tmp_path / "contacts.parquet"
    _write_raw_contacts(path, [{
        "frame_index": 3, "sim_time_ns": 60_000_000,
        "interval_start_sim_time_ns": 60_000_000,
        "interval_end_sim_time_ns": 80_000_000,
        "body_a_path": "/Robot/link06", "body_b_path": "/Object",
        "contact_point_world": [0., 0., 0.], "contact_normal_world": [0., 0., 1.],
    }])
    row = pq.read_table(path).to_pylist()[0]
    assert row["sim_time_ns"] == row["interval_start_sim_time_ns"]
    assert row["interval_end_sim_time_ns"] - row["interval_start_sim_time_ns"] == 20_000_000
