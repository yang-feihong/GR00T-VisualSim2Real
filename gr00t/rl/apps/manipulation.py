"""Shared process lifecycle and explicit task registration for manipulation runs.

Task controllers are imported only at dispatch; scene policy is resolved by
scene assembly and is not selected here from the task name.
"""
import os
import sys
import traceback
from pathlib import Path
from gr00t.rl.data_collection.cancellation import CollectionCancelled, collection_stop_signals, get_stop_request
from gr00t.rl.startup_timing import get_startup_timing,timed_call

from gr00t.rl.apps.bootstrap import configure_lowlevel_import_path

configure_lowlevel_import_path()

from legged_gym.utils.isaaclab_app import launch_app
from gr00t.rl.apps.manipulation_cli import _parser, _default_paths
from gr00t.rl.auto_open.target_noise import SemanticTargetNoiseConfig


def prepare_arguments(argv=None):
    from gr00t.rl.batch_workflow import configure_output_paths
    args = _parser().parse_args(argv)
    from gr00t.rl.data_collection.dagger import validate_dagger_task
    validate_dagger_task(args)
    try:
        args.target_noise_config = SemanticTargetNoiseConfig.from_assignments(args.target_noise)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.max_steps < 1:
        raise SystemExit("--max_steps must be positive")
    if args.task_kind != "door":
        args.enable_doorman_scene = False
    configure_output_paths(args)
    from gr00t.rl.resource_trace import configure
    trace = configure(args.output_dir, device=args.device)
    if trace is not None:
        trace.context.update(task=args.task_kind, seeds=args.episode_seeds or [args.seed],
                             mode='replay' if args.replay_source_dataset_dir else 'control')
    if args.workflow_validation:
        if args.task_kind != 'door' or args.door_scene != 'manual' or args.max_steps != 1:
            raise SystemExit('workflow_validation requires manual Door232 and exactly one control step')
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
        if args.collection_camera_mode != "dual" or args.disable_rgb_cameras:
            raise SystemExit("trajectory replay requires dual camera mode")
        if not (args.replay_source_dataset_dir / "manifest.json").is_file():
            raise SystemExit(
                "trajectory replay source must contain manifest.json: "
                f"{args.replay_source_dataset_dir}"
            )
    return args


@collection_stop_signals()
def main():
    if os.environ.get('AUTO_OPEN_PERSISTENT_SERVER_DIR'):
        from gr00t.rl.auto_open.persistent import serve
        return serve()
    from gr00t.rl.auto_open.persistent import requested_handoff
    command = [sys.executable, *sys.argv]
    handoff = requested_handoff(command, os.environ)
    if handoff is not None:
        os.environ.update(AUTO_OPEN_PERSISTENT_WORKER_ROOT=handoff['worker_root'],
                          AUTO_OPEN_DERIVED_CACHE_ROOT=handoff['derived_cache_root'],
                          AUTO_OPEN_SOURCE_FINGERPRINT=handoff['source_fingerprint_sha256'])
        benchmark = int(os.environ.get('AUTO_OPEN_RANK_WAVE', '1')) == int(handoff['from_wave'])
        os.environ['AUTO_OPEN_REPLAY_BENCHMARK_WINDOW'] = str(handoff.get('replay_benchmark_window', 0) if benchmark else 0)
        os.environ['AUTO_OPEN_REPLAY_BENCHMARK_ROUNDS'] = str(handoff.get('replay_benchmark_rounds', 4))
        from gr00t.rl.auto_open.persistent import client
        print('[persistent-scene] adopting supervisor handoff before Kit launch', flush=True)
        try:
            return client(command)
        except CollectionCancelled:
            raise SystemExit(130)
    from gr00t.rl.batch_workflow import bind_rank_parent_lifetime
    bind_rank_parent_lifetime()
    args = prepare_arguments()
    # Avoid first dlopen of Arrow/FFmpeg after the threaded renderer starts.
    # This also reports a missing codec before spending time assembling rooms.
    from gr00t.rl.data_collection.recording import prepare_recording_runtime

    versions = timed_call('recording.native_libraries',prepare_recording_runtime,
        video=getattr(args, "collection_camera_mode", "none") != "none"
        and not getattr(args, "disable_rgb_cameras", False)
    )
    print(f"[recording] native runtime ready before Kit: {versions}", flush=True)
    if args.task_kind != "door":
        from gr00t.rl.pick.scene import prepare_shared_rank

        if not prepare_shared_rank(args):
            return
    from gr00t.rl.apps.runtime_cache import configure_derived_cache

    configure_derived_cache(args)
    simulation_app = timed_call('kit.launch',launch_app,args)
    # AppLauncher installs its own SIGTERM abort callback during construction.
    get_stop_request().install_signal_handlers()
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

        from gr00t.rl.auto_open.controller import DoorController, Stage

        _run_batched(args, controller_cls=DoorController, stage_enum=Stage)
        return
    except CollectionCancelled:
        from gr00t.rl.resource_trace import finish
        finish('manual_abort')
        get_startup_timing().finish('manual_abort')
        print('[collection] manually aborted; captured episodes finalized', flush=True)
        if args.headless:
            os._exit(130)
        raise
    except BaseException:
        from gr00t.rl.resource_trace import get_trace
        if get_trace() is not None:
            get_trace().close('error')
        get_startup_timing().finish('error')
        traceback.print_exc()
        if args.headless:
            # Renderer teardown can deadlock after an error just as on success.
            # Report failure immediately so the workflow can terminate peers/retry.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        raise
    finally:
        from gr00t.rl.resource_trace import get_trace
        if get_trace() is not None:
            get_trace().close()
        get_startup_timing().finish('run_returned_before_diagnostic_window_end')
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
