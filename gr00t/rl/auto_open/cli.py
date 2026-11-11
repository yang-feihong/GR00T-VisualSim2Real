"""Fixed AutoOpen command-line contract and runtime path resolution."""

import argparse
import json
from pathlib import Path

from legged_gym.utils.helpers import build_common_arg_parser
from legged_gym.utils.isaaclab_app import add_app_launcher_args

from gr00t.rl.data_collection.auto_open_standard import (
    DEFAULT_EE_RECORDING_MODE,
    EE_RECORDING_MODES,
)

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
LOWLEVEL_ROOT = SCRIPT_ROOT / "third_party" / "visual_wholebody_lowlevel"

# [x, y, z, roll, pitch, yaw] in the B2Z1 goal-reference frame.  This is the
# shared physical endpoint for STOW_ARM_AND_CLOSE_GRIPPER and STOW_ARM_AFTER_PUSH.
DEFAULT_ARM_RETRACT_POSE_LOCAL = (
    0.30,
    0.0,
    0.30,
    -1.5707963267948966,
    0.0,
    0.0,
)
DEFAULT_ARM_RETRACT_POSITION_NOISE_RADIUS_M = 0.01
DEFAULT_ARM_RETRACT_ROTATION_NOISE_DEG = 1.0
DEFAULT_RELEASE_HANDLE_HEIGHT_OFFSET_M = 0.01


def _parser() -> argparse.ArgumentParser:
    parser = build_common_arg_parser()
    from gr00t.rl.data_collection.dagger import add_dagger_arguments

    add_dagger_arguments(parser)
    parser.add_argument(
        "--task_kind", choices=("door", "pick_external", "pick_basket"), default="door"
    )
    parser.add_argument('--door_scene', choices=('doorman','vlnverse'), default='doorman')
    parser.add_argument('--door_motion', choices=('push','pull'), default=None)
    from gr00t.rl.vlnverse_doors.final_selection import FINAL_CATALOG_PATH
    parser.add_argument('--doorway_catalog', type=Path, default=FINAL_CATALOG_PATH,
                        help='Fixed final 1187-door catalog; alternate live catalogs are retired')
    parser.add_argument('--doorway_id', default=None)
    parser.add_argument('--door_scene_id', default=None)
    parser.add_argument("--pick_episode_manifest", type=Path)
    parser.add_argument("--pick_scenes_root", type=Path, default=Path("/datasets/vlnverse_scenes"))
    parser.add_argument("--pick_support", default="any")
    parser.add_argument("--pick_scene_id")
    parser.add_argument("--pick_asset")
    parser.add_argument(
        "--pick_operation", choices=("pick_place", "pick_only"), default="pick_only"
    )
    parser.add_argument("--pick_geometry_backend", choices=("native", "packet"), default="native")
    add_app_launcher_args(parser)
    parser.set_defaults(
        num_envs=1,
        enable_doorman_scene=True,
        doorman_randomize_robot_init=True,
        doorman_arm_joint_init_center=(-1.57, 1.75, -0.785, -0.93, 0.0, 0.0),
        doorman_gripper_joint_init=0.0,
        doorman_randomize_door_init_state=False,
        action_delay_mode="undelayed",
        teleop_mode=True,
        mount_deg=90,
        clear_stage_on_close=True,
        # Shared live/replay cameras: reduce single-sample direct-light flicker.
        rtx_direct_lighting_spp=16,
    )
    parser.add_argument(
        "--batched_envs",
        type=int,
        default=0,
        help="Run independent AutoOpen controllers in one vectorized SimulationApp.",
    )
    parser.add_argument(
        "--episode_seeds",
        type=int,
        nargs="+",
        default=None,
        help="Exact episode seed assigned to each environment in the batch.",
    )
    parser.add_argument(
        "--target_noise",
        action="append",
        default=[],
        metavar="NAME=MAX_ABS",
        help=(
            "Set one episode-scoped task-semantic target variation bound. "
            "Repeat for independent variables; omitted variables retain their defaults. Set a bound to 0 to disable it."
        ),
    )
    parser.add_argument(
        "--arm_retract_pose_local",
        type=float,
        nargs=6,
        default=DEFAULT_ARM_RETRACT_POSE_LOCAL,
        metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
        help=(
            "Shared six-DoF EE endpoint for STOW_ARM_AND_CLOSE_GRIPPER and "
            "STOW_ARM_AFTER_PUSH, expressed in the B2Z1 goal-reference frame."
        ),
    )
    parser.add_argument(
        "--arm_retract_position_noise_radius_m",
        type=float,
        default=DEFAULT_ARM_RETRACT_POSITION_NOISE_RADIUS_M,
        help=(
            "Per-entry uniform-volume position randomization radius for "
            "STOW_ARM_AND_CLOSE_GRIPPER and STOW_ARM_AFTER_PUSH."
        ),
    )
    parser.add_argument(
        "--arm_retract_rotation_noise_deg",
        type=float,
        default=DEFAULT_ARM_RETRACT_ROTATION_NOISE_DEG,
        help=(
            "Per-entry independent absolute XYZ Euler randomization bound "
            "for STOW_ARM_AND_CLOSE_GRIPPER and STOW_ARM_AFTER_PUSH."
        ),
    )
    parser.add_argument(
        "--release_handle_height_offset_m", type=float,
        default=DEFAULT_RELEASE_HANDLE_HEIGHT_OFFSET_M,
        help="Fixed release-height offset magnitude: H+offset for a left hinge, H-offset for a right hinge, viewed from the robot approach side.",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--standard_dataset_dir",
        type=Path,
        default=None,
        help=(
            "Opt-in DATA_STANARD.md output root. This passive collector is "
            "disabled by default and does not alter AutoOpen control."
        ),
    )
    parser.add_argument(
        "--replay_source_dataset_dir",
        type=Path,
        default=None,
        help=(
            "Render cameras from canonical accepted trajectories without "
            "advancing physics or running AutoOpen control."
        ),
    )
    parser.add_argument(
        "--replay_render_batch_size",
        type=int,
        default=8,
        help="Maximum replay episodes rendered concurrently per GPU process.",
    )
    parser.add_argument(
        "--arm_color_randomization", choices=("on", "off"), default="on",
        help="Independent episode-constant arm/gripper paint for door and pick tasks.",
    )
    parser.add_argument(
        "--basket_appearance_randomization", choices=("on", "off"), default="on",
        help="Episode-constant basket visual randomization; replay uses recorded appearance.",
    )
    parser.add_argument(
        "--collection_camera_mode",
        choices=("none", "dual", "six"),
        default="none",
        help="Camera set recorded by the sole data-collection path.",
    )
    parser.add_argument(
        "--ee_recording_mode", choices=EE_RECORDING_MODES, default=DEFAULT_EE_RECORDING_MODE,
        help="Dataset EE axes: physical uses URDF axes; legacy applies local-X +90 degrees.",
    )
    parser.add_argument(
        "--camera_mount_position_noise_m",
        type=float,
        default=0.0,
        help=(
            "Standard-data-only radius of the episode-constant camera mount "
            "position error in each parent-link frame."
        ),
    )
    parser.add_argument(
        "--camera_mount_rotation_noise_deg",
        type=float,
        default=0.0,
        help=(
            "Standard-data-only maximum episode-constant camera mount "
            "rotation angle in each nominal camera frame."
        ),
    )
    parser.add_argument(
        "--camera_focal_scale_noise_fraction",
        type=float,
        default=0.0,
        help="Standard-data-only shared fx/fy scale variation per camera.",
    )
    parser.add_argument(
        "--camera_principal_point_noise_px",
        type=float,
        default=0.0,
        help="Standard-data-only principal-point variation radius in pixels.",
    )
    parser.add_argument(
        "--camera_distortion_noise_fraction",
        type=float,
        default=0.0,
        help="Standard-data-only relative variation of fisheye k1 through k4.",
    )
    parser.add_argument("--max_steps", type=int, default=3000)
    parser.add_argument(
        "--pitch_probe_output",
        type=str,
        default=None,
        help="Debug-only JSON output; stop after MOVE_TO_PREGRASP pitch selection.",
    )
    parser.add_argument(
        "--terminal_stage",
        choices=(
            "SUCCESS",
            "MOVE_TO_GRASP",
            "GRASP_OBJECT",
            "PASS_THROUGH_DOORWAY",
            "STOW_ARM_AND_CLOSE_GRIPPER",
            "MOVE_TO_GAP_STATION",
            "INSERT_INTO_DOOR_GAP",
            "PRY_DOOR_OPEN",
            "FOLLOW_WALL_TO_PANEL",
        ),
        default="PASS_THROUGH_DOORWAY",
        help="Stage whose completed acceptance terminates the requested workflow.",
    )
    parser.add_argument(
        "--disable_rgb_cameras",
        action="store_true",
        help="Run physics-only without creating RGB sensors or render products.",
    )
    parser.add_argument(
        "--summary_only",
        action="store_true",
        help="Write per-episode metadata without trajectories or RGB artifacts.",
    )
    parser.add_argument(
        "--debug_trace",
        action="store_true",
        help=(
            "Persist complete per-frame FSM acceptance inputs and events. "
            "This is observational and is enabled only by the debug workflow."
        ),
    )
    parser.add_argument(
        "--robot_side",
        choices=("positive_x", "negative_x"),
        default="positive_x",
        help="Side of the door where the robot starts; positive_x is the default collection setup.",
    )
    parser.add_argument(
        "--position_only_center",
        action="store_true",
        help="Keep EE orientation fixed during INSERT_AROUND_HANDLE.",
    )
    parser.add_argument(
        "--disable_push_base_assist",
        action="store_true",
        help="Keep the base stationary while the arm pushes the door open.",
    )
    return parser


def _resolve_runtime_camera_config(
    args,
    nominal_camera_config: Path,
    *,
    position_radius_m: float = 0.0,
    rotation_angle_deg: float = 0.0,
    focal_scale_fraction: float = 0.0,
    principal_point_radius_px: float = 0.0,
    distortion_relative_fraction: float = 0.0,
):
    """Materialize the sole renderer-facing camera configuration."""
    from gr00t.rl.data_collection.camera_mount_randomization import (
        randomize_camera_mounts,
    )

    nominal_camera_config = Path(nominal_camera_config)
    nominal_config = json.loads(nominal_camera_config.read_text(encoding="utf-8"))
    if getattr(args, "door_scene", "doorman") == "vlnverse":
        # Diagnostic top views must remain below room ceilings. Training cameras
        # retain their original mounts and randomization distribution.
        records=getattr(args,'vlnverse_source_doorways',None)
        if records is None:
            from gr00t.rl.vlnverse_doors.final_selection import load_final_catalog
            data=load_final_catalog(args.doorway_catalog)
            records=[r for r in data['doorways'] if (args.doorway_id is None or r['id']==args.doorway_id)
                     and (args.door_scene_id is None or r['scene_id']==args.door_scene_id)]
        if records:
            camera_z=min(2.1,min(r['center'][2]+r['door_height_m']-.12 for r in records))
            for camera in nominal_config['cameras']:
                if camera['name']=='robot_top_diagnostic':
                    camera['position'][2]=camera_z
    if getattr(args, "task_kind", "door") != "door":
        from gr00t.rl.data_collection.auto_open_standard import camera_streams_for_mode

        names = camera_streams_for_mode(args.collection_camera_mode, task_kind=args.task_kind)
        nominal_config["cameras"] = [
            camera for camera in nominal_config["cameras"] if camera["name"] in names
        ]
        nominal_config["sensor_update_period_s"] = 0.02
        for camera in nominal_config["cameras"]:
            camera["fps"] = 50
    seeds = (
        [int(seed) for seed in args.episode_seeds]
        if args.episode_seeds is not None
        else [int(args.seed if args.seed is not None else 0)]
    )
    runtime_configs = {}
    randomizations = {}
    runtime_paths = {}
    for seed in seeds:
        actual_config, camera_randomization = randomize_camera_mounts(
            nominal_config,
            seed=seed,
            position_radius_m=position_radius_m,
            rotation_angle_deg=rotation_angle_deg,
            focal_scale_fraction=focal_scale_fraction,
            principal_point_radius_px=principal_point_radius_px,
            distortion_relative_fraction=distortion_relative_fraction,
        )
        runtime_config = Path(args.output_dir) / f"runtime_rgb_cameras_seed{seed}.json"
        runtime_config.parent.mkdir(parents=True, exist_ok=True)
        runtime_config.write_text(json.dumps(actual_config, indent=2), encoding="utf-8")
        runtime_configs[seed] = actual_config
        randomizations[seed] = camera_randomization
        runtime_paths[seed] = str(runtime_config)
    args.nominal_rgb_camera_config = str(nominal_camera_config)
    args.rgb_camera_config = runtime_paths[seeds[0]]
    args.episode_camera_configs = runtime_configs
    args.episode_camera_config_paths = runtime_paths
    args.camera_mount_randomizations = randomizations
    args.camera_mount_randomization = randomizations[seeds[0]]


def _default_paths(args):
    repo = SCRIPT_ROOT.parent.parent
    run_dir = (
        repo
        / "ckpt"
        / "b2z1-low"
        / "20260918_102500_is-dc7zasdnsm4oadn4-devmachine-0_gpu2_agent1_uhryvo2cn"
    )
    if not args.ckpt_path:
        args.ckpt_path = str(run_dir / "model_54000.pt")
    if not args.run_metadata_path:
        args.run_metadata_path = str(run_dir / "run_metadata.json")
    if not args.robot_usd_path:
        args.robot_usd_path = str(
            repo / "gr00t" / "rl" / "data" / "robots" / "b2z1_lab30" / "b2z1.usd"
        )
    from gr00t.rl.utils.b2z1_asset import set_robot_usd

    set_robot_usd(args.robot_usd_path)
    if args.standard_dataset_dir is not None:
        if args.collection_camera_mode == "none":
            if not args.disable_rgb_cameras:
                raise SystemExit("camera mode none requires --disable_rgb_cameras")
            args.rgb_camera_config = None
            args.camera_mount_randomization = {}
            args.camera_mount_randomizations = {}
            args.episode_camera_configs = {}
            args.episode_camera_config_paths = {}
            return
        nominal_camera_config = Path(
            LOWLEVEL_ROOT
            / "legged_gym"
            / "scripts"
            / (
                "rgb_cameras_dataset.json"
                if args.collection_camera_mode == "dual"
                else "rgb_cameras.json"
            )
        )
        if getattr(args, "task_kind", "door") != "door":
            nominal_camera_config = SCRIPT_ROOT / "pick/cameras.json"
        _resolve_runtime_camera_config(
            args,
            nominal_camera_config,
            position_radius_m=args.camera_mount_position_noise_m,
            rotation_angle_deg=args.camera_mount_rotation_noise_deg,
            focal_scale_fraction=args.camera_focal_scale_noise_fraction,
            principal_point_radius_px=args.camera_principal_point_noise_px,
            distortion_relative_fraction=args.camera_distortion_noise_fraction,
        )
    elif args.disable_rgb_cameras:
        args.rgb_camera_config = None
    else:
        nominal_camera_config = Path(
            args.rgb_camera_config
            if args.rgb_camera_config
            else (LOWLEVEL_ROOT / "legged_gym" / "scripts" / "rgb_cameras.json")
        )
        _resolve_runtime_camera_config(
            args,
            nominal_camera_config,
        )
    if not hasattr(args, "nominal_rgb_camera_config"):
        args.nominal_rgb_camera_config = args.rgb_camera_config
    if not hasattr(args, "camera_mount_randomization"):
        args.camera_mount_randomization = {
            "enabled": False,
            "position_radius_m": 0.0,
            "rotation_angle_deg": 0.0,
            "episode_constant": True,
            "samples": {},
        }
