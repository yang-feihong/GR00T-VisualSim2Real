"""Shared process lifecycle and explicit task registration for manipulation runs.

Task controllers are imported only at dispatch; scene policy is resolved by
scene assembly and is not selected here from the task name.
"""
import os
import sys
import traceback
from pathlib import Path

from gr00t.rl.apps.bootstrap import configure_lowlevel_import_path

configure_lowlevel_import_path()

from legged_gym.utils.isaaclab_app import launch_app
from gr00t.rl.apps.manipulation_cli import _parser, _default_paths
from gr00t.rl.auto_open.target_noise import SemanticTargetNoiseConfig


def main():
    from gr00t.rl.batch_workflow import bind_rank_parent_lifetime

    bind_rank_parent_lifetime()
    args = _parser().parse_args()
    try:
        args.target_noise_config = SemanticTargetNoiseConfig.from_assignments(args.target_noise)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.max_steps < 1:
        raise SystemExit("--max_steps must be positive")
    if args.task_kind != "door":
        args.enable_doorman_scene = False
    _default_paths(args)
    for label, path in (
        ("checkpoint", args.ckpt_path),
        ("run metadata", args.run_metadata_path),
        ("robot USD", args.robot_usd_path),
    ):
        if path and not Path(path).is_file():
            raise SystemExit(f"{label} not found: {path}")
    if args.rgb_camera_config and not Path(args.rgb_camera_config).is_file():
        raise SystemExit(f"RGB camera config not found: {args.rgb_camera_config}")
    if args.batched_envs < 1:
        raise SystemExit(
            "AutoOpen has one vectorized execution path; use the fixed launcher "
            "which supplies --batched_envs."
        )
    if args.episode_seeds is not None:
        if len(args.episode_seeds) != args.batched_envs:
            raise SystemExit("--episode_seeds must contain exactly --batched_envs values")
        if len(set(args.episode_seeds)) != len(args.episode_seeds):
            raise SystemExit("--episode_seeds must not contain duplicates")
    if args.replay_source_dataset_dir is not None:
        if args.standard_dataset_dir is None:
            raise SystemExit("trajectory replay requires --standard_dataset_dir")
        if args.collection_camera_mode != "dual" or args.disable_rgb_cameras:
            raise SystemExit("trajectory replay requires dual camera mode")
        if not (args.replay_source_dataset_dir / "manifest.json").is_file():
            raise SystemExit(
                "trajectory replay source must contain manifest.json: "
                f"{args.replay_source_dataset_dir}"
            )
    camera_mount_noise_enabled = bool(
        args.camera_mount_position_noise_m > 0.0
        or args.camera_mount_rotation_noise_deg > 0.0
        or args.camera_focal_scale_noise_fraction > 0.0
        or args.camera_principal_point_noise_px > 0.0
        or args.camera_distortion_noise_fraction > 0.0
    )
    if camera_mount_noise_enabled and args.standard_dataset_dir is None:
        raise SystemExit(
            "camera mount randomization is only supported for standard data collection"
        )
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        suggested = Path.cwd() / "doorman_dataset"
        raise SystemExit(
            f"Cannot write output directory {args.output_dir}: permission denied. "
            f"Use a writable path such as {suggested} or /tmp/doorman_dataset."
        ) from exc
    if args.task_kind != "door":
        from gr00t.rl.pick.scene import prepare_shared_rank

        if not prepare_shared_rank(args):
            return
    from gr00t.rl.apps.runtime_cache import configure_derived_cache

    configure_derived_cache(args)
    simulation_app = launch_app(args)
    try:
        if args.task_kind != "door":
            from gr00t.rl.pick.scene import run_shared_rank

            run_shared_rank(args)
            return
        if args.replay_source_dataset_dir is not None:
            from gr00t.rl.auto_open.replay import run_trajectory_replay

            run_trajectory_replay(args)
            return
        from gr00t.rl.auto_open.runtime import _run_batched

        from gr00t.rl.scripts.doorman_auto_open import DoorController, Stage

        _run_batched(args, controller_cls=DoorController, stage_enum=Stage)
        return
    except BaseException:
        traceback.print_exc()
        if args.headless:
            # Renderer teardown can deadlock after an error just as on success.
            # Report failure immediately so the workflow can terminate peers/retry.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        raise
    finally:
        # Isaac Sim 5.1 can deadlock in the headless render callback during
        # SimulationApp.close().  Process teardown releases those resources;
        # interactive runs still use the normal close path.
        if not args.headless and simulation_app is not None and hasattr(simulation_app, "close"):
            simulation_app.close()
        if args.headless:
            # All writers and the task runner have finalized before returning
            # here. Kit's native plugin destructors can also deadlock during
            # interpreter exit, even when SimulationApp.close() is skipped.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
