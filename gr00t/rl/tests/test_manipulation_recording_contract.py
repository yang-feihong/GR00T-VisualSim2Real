"""Door and pick always record trajectories, including physics-only runs."""

from pathlib import Path

import pytest

from gr00t.rl.apps.manipulation_cli import _default_paths, _parser
from gr00t.rl.batch_workflow import configure_output_paths, rank_command


def test_dagger_canonical_keeps_inference_cameras_without_recording_images(tmp_path, monkeypatch):
    monkeypatch.delenv('AUTO_OPEN_RANK', raising=False)
    args=_parser().parse_args(['--dagger','--output_dir',str(tmp_path),
        '--collection_camera_mode','none','--episode_seeds','0','1'])
    configure_output_paths(args)
    _default_paths(args)
    assert args.collection_camera_mode=='none' and not args.disable_rgb_cameras
    assert set(args.episode_camera_configs)=={0,1}
    names={c['name'] for c in args.episode_camera_configs[0]['cameras']}
    assert names=={'base_0_rgb','left_wrist_0_rgb'}
    assert args.dataset_dir.is_dir()


def test_dagger_canonical_rejects_disabled_inference_cameras(tmp_path):
    args=_parser().parse_args(['--dagger','--output_dir',str(tmp_path),
        '--collection_camera_mode','none','--disable_rgb_cameras'])
    with pytest.raises(SystemExit,match='inference cameras'):
        _default_paths(args)


def test_dagger_inference_and_replay_resolve_identical_randomized_cameras(tmp_path, monkeypatch):
    monkeypatch.delenv('AUTO_OPEN_RANK', raising=False)
    common = ['--camera_mount_position_noise_m', '.02',
              '--camera_mount_rotation_noise_deg', '15',
              '--camera_focal_scale_noise_fraction', '.08',
              '--camera_principal_point_noise_px', '5',
              '--camera_distortion_noise_fraction', '.10']
    configs = []
    for mode, extra, seeds in [('none', ['--dagger'], list(range(50))),
                               ('dual', [], [17, 23])]:
        args = _parser().parse_args([
            '--output_dir', str(tmp_path/mode), '--collection_camera_mode', mode,
            '--seed', str(seeds[0]), '--episode_seeds', *map(str, seeds), *extra, *common])
        configure_output_paths(args)
        _default_paths(args)
        configs.append({seed: args.episode_camera_configs[seed] for seed in (17, 23)})
    assert configs[0] == configs[1]


@pytest.mark.parametrize("task", ["door", "pick_external", "pick_basket"])
def test_physics_only_run_always_has_dataset_output(tmp_path, monkeypatch, task):
    monkeypatch.delenv("AUTO_OPEN_RANK", raising=False)
    args = _parser().parse_args([
        "--task_kind", task, "--output_dir", str(tmp_path),
        "--collection_camera_mode", "none", "--disable_rgb_cameras",
    ])
    configure_output_paths(args)
    _default_paths(args)
    assert args.dataset_dir == tmp_path / "shards"
    assert args.dataset_dir.is_dir()
    assert args.output_dir == tmp_path / "logs/rank0-control"
    assert args.output_dir.is_dir()
    assert args.rgb_camera_config is None


@pytest.mark.parametrize("task", ["door", "pick_external", "pick_basket"])
@pytest.mark.parametrize("removed", [["--summary_only"], ["--standard_dataset_dir", "/tmp/obsolete"]])
def test_removed_recording_switches_are_rejected(task, removed):
    with pytest.raises(SystemExit) as error:
        _parser().parse_args(["--task_kind", task, "--output_dir", "/tmp/output", *removed])
    assert error.value.code == 2


def test_managed_rank_preserves_dataset_and_log_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTO_OPEN_RANK", "3")
    command = rank_command(Path("entry.py"), [], tmp_path, [10, 14])
    args = _parser().parse_args(command[2:])
    configure_output_paths(args)
    assert args.dataset_dir == tmp_path / "shards"
    assert args.output_dir == tmp_path / "logs/rank3-control"
    assert args.episode_seeds == [10, 14]


@pytest.mark.parametrize('task', ['door', 'pick_external', 'pick_basket'])
def test_omitted_output_uses_shared_default(tmp_path, monkeypatch, task):
    import gr00t.rl.data_collection.output_layout as layout
    monkeypatch.setattr(layout, 'REPOSITORY_ROOT', tmp_path)
    args = _parser().parse_args(['--task_kind', task, '--episode_seeds', '2', '4'])
    configure_output_paths(args)
    root = args.dataset_dir.parent
    assert root.parent == layout.data_root(task) / 'canonical'
    assert args.output_dir == root / 'logs/rank0-control'
    assert args.dataset_dir.is_dir()
