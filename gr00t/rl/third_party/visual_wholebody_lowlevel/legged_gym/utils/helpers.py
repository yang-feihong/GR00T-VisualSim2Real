from __future__ import annotations

import argparse
import ast
import math
import sys
from pathlib import Path

import torch
from gr00t.rl.utils.z1_gains import Z1_DAMPING, Z1_STIFFNESS

LOW_LEVEL_ROOT = Path(__file__).resolve().parents[2]
for p in [str(LOW_LEVEL_ROOT)]:
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

from legged_gym.utils import isaaclab_app, run_metadata
from legged_gym.utils.b2z1_mount import mount_deg_to_rad

OBSERVATION_BASE_PROPRIO = 2 + 3 + 18 + 18 + 12 + 3 + 3 + 3
COMMAND_SCHEDULE_NAMES = (
    "lin_vel_x_min_schedule",
    "lin_vel_x_max_schedule",
    "lin_vel_y_schedule",
    "ang_vel_yaw_schedule",
    "non_omni_pos_y_schedule",
)
GAIT_FREQUENCY_FEATURE_NAMES = (
    "gait_frequency_min",
    "gait_frequency_max",
    "gait_frequency_lin_vel_ref",
    "gait_frequency_ang_vel_ref",
    "gait_frequency_ang_vel_weight",
)
GAIT_PATTERNS = ("fixed_trot", "adaptive_trot")


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in ("1", "true", "yes", "y", "on"):
        return True
    if value in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value!r}")


def format_float_sequence(values, precision=3):
    eps = 0.5 * (10 ** -precision)
    formatted = []
    for value in values:
        value = float(value)
        if abs(value) < eps:
            value = 0.0
        formatted.append(f"{value:.{precision}f}")
    return "[" + ", ".join(formatted) + "]"


def format_env_vec(tensor, env_id=0, precision=3):
    return format_float_sequence(tensor[env_id].detach().cpu().tolist(), precision=precision)


def observes_goal_height_reference_mask(cfg) -> bool:
    return bool(
        cfg.goal_ee.sphere_center.mixed_height_reference
        or cfg.goal_ee.ranges.ee_goal_sampling_mode in ("body_importance", "body_importance_single_dir")
    )


def compute_num_proprio_from_features(cfg) -> int:
    num_proprio = OBSERVATION_BASE_PROPRIO
    if bool(cfg.env.observe_foot_contacts):
        num_proprio += 4
    if observes_goal_height_reference_mask(cfg):
        num_proprio += 1
    if bool(cfg.env.observe_gait_commands):
        num_proprio += 1 + 4
    return int(num_proprio)


def sync_observation_dims(cfg):
    cfg.action_space = cfg.env.num_actions
    cfg.env.num_observations = cfg.env.num_proprio * (cfg.env.history_len + 1) + cfg.env.num_priv
    cfg.observation_space = cfg.env.num_observations


def parse_float_schedule(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [float(part) for part in value]

    text = str(value).strip()
    if text == "":
        return None
    if text[0] in "[(":
        parsed = ast.literal_eval(text)
        if not isinstance(parsed, (list, tuple)):
            raise ValueError(f"Expected schedule list/tuple, got {type(parsed).__name__}: {value!r}")
        return [float(part) for part in parsed]
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def build_common_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="b2z1", choices=["b2z1"])
    parser.add_argument("--proj_name", type=str, default="")
    parser.add_argument("--exptid", type=str, default="")
    parser.add_argument("--checkpoint", type=str, default="-1")
    parser.add_argument("--ckpt_path", type=str, default="")
    parser.add_argument("--log_root", type=str, default="")
    parser.add_argument("--run_metadata_path", type=str, default="")
    parser.add_argument("--sim_device", type=str, default="cuda:0")
    parser.add_argument("--rl_device", type=str, default="cuda:0")
    parser.add_argument("--viewer_display_mode", type=str, default="mesh")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--env_spacing", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--teleop_mode", action="store_true")
    parser.add_argument("--teleop_input_regularization", action="store_true")
    parser.add_argument("--action_delay_mode", type=str, default=None)
    parser.add_argument("--scene_usd_path", type=str, default=None)
    parser.add_argument("--scene_prim_path", type=str, default=None)
    parser.add_argument("--scene_position", type=float, nargs=3, default=None)
    parser.add_argument("--enable_doorman_scene", action="store_true")
    parser.add_argument("--doorman_door_open_lr", type=str, choices=["left", "right"], default=None)
    parser.add_argument("--doorman_door_open_io", type=str, choices=["in", "out"], default="in")
    parser.add_argument("--doorman_randomize_robot_init", type=str_to_bool, nargs="?", const=True, default=True)
    parser.add_argument("--doorman_robot_init_height", type=float, default=None)
    parser.add_argument("--doorman_arm_joint_init_center", type=float, nargs=6, default=None)
    parser.add_argument("--doorman_gripper_joint_init", type=float, default=None)
    parser.add_argument("--doorman_randomize_door_init_state", type=str_to_bool, nargs="?", const=True, default=False)
    parser.add_argument("--robot_usd_path", type=str, default=None)
    parser.add_argument("--mount_deg", type=float, default=None)
    parser.add_argument("--ee_goal_obs_mode", type=str, default=None)
    parser.add_argument(
        "--ee_goal_sampling_mode",
        type=str,
        default=None,
        choices=["arm_front_sphere", "fk_reachable", "omnidirectional", "body_importance", "body_importance_single_dir"],
    )
    parser.add_argument("--trunk_follow_arm_obs_mode", type=str, default=None)
    parser.add_argument("--trunk_follow_ratio", type=float, default=None)
    parser.add_argument("--mixed_height_reference", type=str_to_bool, nargs="?", const=True, default=None)
    parser.add_argument("--observe_gait_commands", action="store_true")
    parser.add_argument("--observe_foot_contacts", type=str_to_bool, nargs="?", const=True, default=None)
    parser.add_argument("--omnidirectional_pos_y", action="store_true")
    parser.add_argument("--gait_frequency_min", type=float, default=None)
    parser.add_argument("--gait_frequency_max", type=float, default=None)
    parser.add_argument("--episode_length_s", type=float, default=None)
    parser.add_argument("--lin_vel_x_min_schedule", type=str, default=None)
    parser.add_argument("--lin_vel_x_max_schedule", type=str, default=None)
    parser.add_argument("--lin_vel_y_schedule", type=str, default=None)
    parser.add_argument("--ang_vel_yaw_schedule", type=str, default=None)
    parser.add_argument("--non_omni_pos_y_schedule", type=str, default=None)
    parser.add_argument("--reward_scale_preset", type=str, default=None)
    parser.add_argument("--rgb_camera_config", type=str, default=None)
    parser.add_argument("--rgb_camera_backend", type=str, default="auto", choices=["auto", "camera", "tiled"])
    parser.add_argument("--xr_publish_rgb_camera", type=str_to_bool, nargs="?", const=True, default=False)
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--static_default_pose", action="store_true")
    parser.add_argument("--print_timing_breakdown", action="store_true")
    parser.add_argument("--curriculum_iter", type=float, default=None)
    parser.add_argument("--print_force_sensor_every", type=int, default=None)
    parser.add_argument("--wandb_group", type=str, default="")
    return parser


def build_deployment_actor_obs(obs: torch.Tensor, num_proprio, num_priv, history_len) -> torch.Tensor:
    num_proprio = int(num_proprio)
    num_priv = int(num_priv)
    history_len = int(history_len)
    expected_obs_dim = num_proprio * (history_len + 1) + num_priv
    if int(obs.shape[1]) != expected_obs_dim:
        raise ValueError(f"Expected obs dim {expected_obs_dim}, got {int(obs.shape[1])}")
    return torch.cat(
        (
            obs[:, :num_proprio],
            obs[:, num_proprio + num_priv :],
        ),
        dim=1,
    )


def _validate_checkpoint_robot_args(features: dict):
    robot_ablation = str(features.get("robot_ablation") or "none").strip().lower()
    leg_collision_scale = float(features.get("leg_collision_scale", 1.0))
    if robot_ablation not in ("", "none") or leg_collision_scale != 1.0:
        raise ValueError(
            "This trimmed B2Z1 deployment adapter only supports the current low-level checkpoints "
            "with robot_ablation='none' and leg_collision_scale=1.0."
        )


def _apply_checkpoint_goal_and_observation_args(cfg, features: dict):
    cfg.env.ee_goal_obs_mode = str(features["ee_goal_obs_mode"])
    cfg.goal_ee.ranges.ee_goal_sampling_mode = str(features["ee_goal_sampling_mode"])
    cfg.goal_ee.sphere_center.mixed_height_reference = bool(features["mixed_height_reference"])
    cfg.env.observe_gait_commands = bool(features["observe_gait_commands"])
    cfg.env.observe_foot_contacts = bool(features["observe_foot_contacts"])
    if "arm_dof_state_obs_scale" in features:
        cfg.env.arm_dof_state_obs_scale = float(features["arm_dof_state_obs_scale"])


def _apply_checkpoint_observation_dim_args(cfg, metadata: dict):
    env_metadata = metadata["env_cfg"]["env"]
    cfg.env.num_priv = int(env_metadata["num_priv"])
    cfg.env.history_len = int(env_metadata["history_len"])


def _apply_checkpoint_policy_control_args(cfg, metadata: dict):
    saved_cfg = metadata["env_cfg"]
    env_metadata = saved_cfg["env"]
    control_metadata = saved_cfg["control"]
    normalization_metadata = saved_cfg["normalization"]

    saved_default_joint_angles = saved_cfg["init_state"]["default_joint_angles"]
    for joint_name in cfg.policy_joint_names[:12]:
        cfg.default_joint_angles[joint_name] = float(saved_default_joint_angles[joint_name])
    cfg.decimation = int(control_metadata["decimation"])
    cfg.control.action_scale = [float(value) for value in control_metadata["action_scale"]]
    cfg.control.stiffness = {
        str(name): float(value) for name, value in control_metadata["stiffness"].items()
    }
    cfg.control.damping = {
        str(name): float(value) for name, value in control_metadata["damping"].items()
    }
    # Policy-training metadata still governs the legs, not today's arm drives.
    cfg.control.stiffness.update(Z1_STIFFNESS)
    cfg.control.damping.update(Z1_DAMPING)
    cfg.control.clip_actions = float(normalization_metadata["clip_actions"])
    cfg.control.clip_observations = float(normalization_metadata["clip_observations"])
    cfg.obs_scales = {
        name: float(normalization_metadata["obs_scales"][name])
        for name in ("lin_vel", "ang_vel", "dof_pos", "dof_vel")
    }
    cfg.commands_scale = [
        cfg.obs_scales["lin_vel"],
        cfg.obs_scales["lin_vel"],
        cfg.obs_scales["ang_vel"],
    ]
    if "action_delay" in env_metadata:
        cfg.action_delay = int(env_metadata["action_delay"])
        cfg.env.action_delay = int(env_metadata["action_delay"])
    if "action_delay_mode" in env_metadata:
        cfg.action_delay_mode = str(env_metadata["action_delay_mode"])
        cfg.env.action_delay_mode = str(env_metadata["action_delay_mode"])


def _apply_checkpoint_gait_args(cfg, features: dict):
    gait_pattern = str(features["gait_pattern"]).lower()
    if gait_pattern not in GAIT_PATTERNS:
        raise ValueError(f"Unsupported checkpoint gait_pattern: {features['gait_pattern']}")
    cfg.env.gait_pattern = gait_pattern
    if "trot_swing_duration_max_s" in features:
        cfg.env.trot_swing_duration_max_s = float(features["trot_swing_duration_max_s"])
    if "gait_transition_duration_s" in features:
        cfg.env.gait_transition_duration_s = float(features["gait_transition_duration_s"])
    if gait_pattern == "adaptive_trot":
        cfg.env.gait_max_stride_x = float(features["gait_max_stride_x"])
        cfg.env.gait_max_stride_y = float(features["gait_max_stride_y"])
    else:
        fixed_frequency = float(features["fixed_trot_frequency"])
        if fixed_frequency <= 0.0:
            raise ValueError(f"fixed_trot_frequency must be positive, got {fixed_frequency}")
        cfg.env.fixed_trot_frequency = fixed_frequency


def _apply_checkpoint_command_schedule_args(cfg, metadata: dict):
    commands_metadata = metadata["env_cfg"]["commands"]
    for name in ("lin_vel_x_clip", "lin_vel_y_clip", "ang_vel_yaw_clip"):
        value = float(commands_metadata[name])
        if value < 0.0:
            raise ValueError(f"Checkpoint command threshold {name} must be non-negative, got {value}")
        setattr(cfg.commands, name, value)
    for name in COMMAND_SCHEDULE_NAMES:
        parsed = parse_float_schedule(commands_metadata[name])
        if parsed is not None:
            setattr(cfg.commands, name, parsed)


def _apply_cli_basic_env_args(cfg, args):
    cfg.sim.device = str(args.sim_device)
    cfg.scene.num_envs = int(args.num_envs)
    cfg.env.num_envs = int(args.num_envs)
    if args.env_spacing is not None:
        cfg.scene.env_spacing = float(args.env_spacing)
    cfg.env.teleop_mode = bool(args.teleop_mode)
    cfg.env.teleop_input_regularization = bool(args.teleop_input_regularization)
    if args.action_delay_mode is not None:
        cfg.action_delay_mode = args.action_delay_mode
        cfg.env.action_delay_mode = args.action_delay_mode


def _apply_cli_scene_args(cfg, args):
    if args.enable_doorman_scene and args.scene_usd_path:
        raise ValueError("--enable_doorman_scene and --scene_usd_path cannot be used together")
    if args.scene_usd_path is not None:
        cfg.scene_usd_path = args.scene_usd_path
    if args.scene_prim_path is not None:
        cfg.scene_prim_path = args.scene_prim_path
    if args.scene_position is not None:
        cfg.scene_position = [float(value) for value in args.scene_position]
    if args.enable_doorman_scene:
        from legged_gym.envs.manip_loco.training_doorman_scene import (
            build_grouped_training_doorman_door_cfgs,
        )

        cfg.enable_doorman_scene = True
        cfg.scene.replicate_physics = False
        # Keep GPU contact-island ordering independent of the vector batch.
        cfg.sim.physx.enable_enhanced_determinism = True
        cfg.sim.physx.gpu_max_num_partitions = 1
        cfg.doorman_randomize_robot_init = bool(args.doorman_randomize_robot_init)
        cfg.doorman_robot_side = str(getattr(args, "robot_side", "positive_x"))
        if args.doorman_robot_init_height is not None:
            cfg.doorman_robot_init_height = float(args.doorman_robot_init_height)
        initial_position = list(cfg.robot.init_state.pos)
        initial_position[2] = float(cfg.doorman_robot_init_height)
        cfg.robot.init_state.pos = tuple(initial_position)
        if args.doorman_arm_joint_init_center is not None:
            cfg.doorman_arm_joint_init_center = [
                float(value) for value in args.doorman_arm_joint_init_center
            ]
        cfg.doorman_gripper_joint_init = args.doorman_gripper_joint_init
        cfg.doorman_randomize_door_init_state = bool(args.doorman_randomize_door_init_state)
        cfg.doorman_door = None
        cfg.doorman_door_groups = build_grouped_training_doorman_door_cfgs(
            int(args.num_envs),
            int(args.seed if args.seed is not None else 0),
            physics_only=bool(getattr(args, "disable_rgb_cameras", False)),
            door_open_lr=args.doorman_door_open_lr,
            door_open_io=args.doorman_door_open_io,
            episode_seeds=getattr(args, "episode_seeds", None),
            source_asset_snapshots=getattr(
                args, "doorman_source_asset_snapshots", None
            ),
        )
        cfg.doorman_episode_seeds = (
            None
            if getattr(args, "episode_seeds", None) is None
            else tuple(int(value) for value in args.episode_seeds)
        )
        if getattr(args, "door_scene", "doorman") == "vlnverse":
            from gr00t.rl.vlnverse_doors.runtime import configure_scene
            configure_scene(cfg, args)
        print("[doorman] using the high-level training DoorSpawner configuration")


def _apply_cli_robot_args(cfg, args, for_play: bool, checkpoint_features):
    from gr00t.rl.utils.b2z1_asset import read_arm_mount, set_robot_usd

    del for_play, checkpoint_features
    if args.robot_usd_path is not None:
        cfg.robot_usd_path = str(Path(args.robot_usd_path).resolve())
    if not Path(cfg.robot_usd_path).is_file():
        raise FileNotFoundError(f"B2Z1 USD not found: {cfg.robot_usd_path}")
    cfg.robot.spawn.usd_path = cfg.robot_usd_path
    set_robot_usd(cfg.robot_usd_path)
    mount_xyz, mount_yaw = read_arm_mount()
    if args.mount_deg is not None:
        yaw_error = math.remainder(mount_deg_to_rad(args.mount_deg) - mount_yaw, 2 * math.pi)
        if abs(yaw_error) > 1e-6:
            raise ValueError("--mount_deg must agree with the mounting rotation in the robot USD")
    cfg.goal_ee.urdf_mount.arm_base_offset = list(mount_xyz)
    cfg.goal_ee.urdf_mount.mount_yaw_offset = mount_yaw


def _apply_cli_goal_and_observation_args(cfg, args):
    if args.ee_goal_obs_mode is not None:
        cfg.env.ee_goal_obs_mode = args.ee_goal_obs_mode
    if args.ee_goal_sampling_mode is not None:
        cfg.goal_ee.ranges.ee_goal_sampling_mode = args.ee_goal_sampling_mode
    if args.mixed_height_reference is not None:
        cfg.goal_ee.sphere_center.mixed_height_reference = bool(args.mixed_height_reference)
    if args.observe_gait_commands:
        cfg.env.observe_gait_commands = True
    if args.observe_foot_contacts is not None:
        cfg.env.observe_foot_contacts = bool(args.observe_foot_contacts)
    if args.trunk_follow_arm_obs_mode is not None:
        cfg.env.trunk_follow_arm_obs_mode = args.trunk_follow_arm_obs_mode
    if args.trunk_follow_ratio is not None:
        cfg.goal_ee.sphere_center.trunk_follow_ratio = float(args.trunk_follow_ratio)
    if args.omnidirectional_pos_y:
        cfg.goal_ee.ranges.ee_goal_sampling_mode = "omnidirectional"


def _apply_cli_gait_args(cfg, args):
    if args.gait_frequency_min is not None:
        cfg.env.gait_frequency_min = float(args.gait_frequency_min)
    if args.gait_frequency_max is not None:
        cfg.env.gait_frequency_max = float(args.gait_frequency_max)


def _apply_cli_episode_args(cfg, args):
    if args.episode_length_s is not None:
        cfg.episode_length_s = float(args.episode_length_s)


def _apply_cli_command_schedule_args(cfg, args):
    for name in COMMAND_SCHEDULE_NAMES:
        raw_value = vars(args)[name]
        parsed = parse_float_schedule(raw_value)
        if parsed is not None:
            setattr(cfg.commands, name, parsed)


def _apply_cli_reward_args(cfg, args, apply_reward_scale_preset):
    if args.reward_scale_preset is not None:
        apply_reward_scale_preset(cfg, args.reward_scale_preset)


def _apply_cli_rgb_camera_args(cfg, args):
    rgb_camera_config = isaaclab_app.load_rgb_camera_specs(args.rgb_camera_config)
    cfg.rgb_camera_backend = args.rgb_camera_backend
    cfg.rgb_camera_shared_sidecar = bool(
        getattr(args, "rgb_camera_shared_sidecar", False)
    )
    cfg.rgb_camera_sidecar_pool_size = int(
        getattr(args, "rgb_camera_sidecar_pool_size", 1)
    )
    if rgb_camera_config is None:
        return

    cfg.rgb_camera_specs = list(rgb_camera_config["cameras"])
    cfg.rgb_camera_draw_in_viewer = bool(rgb_camera_config["draw_in_viewer"])
    sensor_update_period_s = rgb_camera_config.get("sensor_update_period_s")
    if sensor_update_period_s is not None:
        if float(sensor_update_period_s) <= 0.0:
            raise ValueError("RGB sensor_update_period_s must be positive")
        cfg.rgb_camera_update_period_s = float(sensor_update_period_s)


def _apply_cli_play_args(cfg, args):
    cfg.enable_height_scan = False
    # DoorMan uses measured finger contact as the gate before handle
    # rotation.  Keep the sensor enabled for that scene; regular policy
    # playback retains the cheaper no-contact configuration.
    cfg.enable_contact_sensor = bool(getattr(args, "enable_doorman_scene", False))
    cfg.compute_rewards = False
    cfg.profile_env_step = bool(args.print_timing_breakdown)
    cfg.check_terminations = False
    cfg.robot.spawn.activate_contact_sensors = bool(cfg.enable_contact_sensor)
    # Playback and data collection share the validated AutoOpen dynamics.
    # The imported B2Z1 geometry contains intentional adjacent-link overlap,
    # so enabling articulation self-collision creates nonphysical link06/link04
    # impulses and changes task capability.
    cfg.robot.spawn.articulation_props.enabled_self_collisions = False
    cfg.env.teleop_debug = False
    cfg.commands.curriculum_playback_counter = (
        float(args.curriculum_iter)
        if args.curriculum_iter is not None
        else float(run_metadata.resolved_checkpoint_number(args))
    )


def build_env_cfg(args, for_play=False):
    from gr00t.rl.utils.b2z1_asset import set_robot_usd

    if args.robot_usd_path is not None:
        set_robot_usd(args.robot_usd_path)
    from legged_gym.envs.manip_loco.b2z1_config import B2Z1IsaacLabCfg, apply_reward_scale_preset

    cfg = B2Z1IsaacLabCfg()
    metadata = run_metadata.load_checkpoint_metadata(args) if for_play else None
    if metadata is None:
        checkpoint_features = None
    else:
        checkpoint_features = metadata["checkpoint_features"]
        _validate_checkpoint_robot_args(checkpoint_features)
        _apply_checkpoint_goal_and_observation_args(cfg, checkpoint_features)
        _apply_checkpoint_observation_dim_args(cfg, metadata)
        _apply_checkpoint_gait_args(cfg, checkpoint_features)
        _apply_checkpoint_policy_control_args(cfg, metadata)
        _apply_checkpoint_command_schedule_args(cfg, metadata)

    _apply_cli_basic_env_args(cfg, args)
    _apply_cli_scene_args(cfg, args)
    _apply_cli_robot_args(cfg, args, for_play, checkpoint_features)
    _apply_cli_goal_and_observation_args(cfg, args)
    _apply_cli_gait_args(cfg, args)
    _apply_cli_episode_args(cfg, args)
    _apply_cli_command_schedule_args(cfg, args)
    _apply_cli_reward_args(cfg, args, apply_reward_scale_preset)
    _apply_cli_rgb_camera_args(cfg, args)
    if for_play:
        _apply_cli_play_args(cfg, args)

    cfg.env.num_proprio = compute_num_proprio_from_features(cfg)
    sync_observation_dims(cfg)

    if cfg.rgb_camera_specs:
        cfg.sim.render_interval = max(1, int(round(float(cfg.rgb_camera_update_period_s) / float(cfg.sim.dt))))
    else:
        cfg.sim.render_interval = int(cfg.decimation)
    return cfg

def _load_run_metadata_for_checkpoint(ckpt_path: str) -> dict:
    ckpt = Path(ckpt_path).resolve()
    metadata = run_metadata.load_run_metadata(ckpt.parent)
    if metadata is None:
        raise FileNotFoundError(
            f"No run_metadata*.json found next to checkpoint {ckpt}. "
            "Cannot reconstruct low-level policy config from training metadata."
        )
    return metadata


def _metadata_value(metadata: dict, path: tuple[str, ...]):
    value = metadata
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise KeyError(".".join(path))
        value = value[key]
    return value


def _actor_critic_kwargs_from_metadata(metadata: dict, ckpt: dict) -> dict:
    policy_cfg = _metadata_value(metadata, ("train_cfg", "policy"))
    num_prop = int(_metadata_value(metadata, ("env_cfg", "env", "num_proprio")))
    num_priv = int(_metadata_value(metadata, ("env_cfg", "env", "num_priv")))
    num_hist = int(_metadata_value(metadata, ("env_cfg", "env", "history_len")))
    state_dict = ckpt["model_state_dict"]

    history_weight = state_dict.get("actor.history_encoder.encoder.0.weight")
    actor_weight = state_dict.get("actor.actor_backbone.0.weight")
    critic_weight = state_dict.get("critic.critic_backbone.0.weight")
    if history_weight is None or actor_weight is None or critic_weight is None:
        raise RuntimeError("Checkpoint is missing low-level policy weights required for metadata validation.")

    priv_encoder_dims = list(policy_cfg["priv_encoder_dims"])
    priv_latent_dim = int(priv_encoder_dims[-1]) if priv_encoder_dims else num_priv
    expected = {
        "num_prop": int(history_weight.shape[1]),
        "actor_input": int(actor_weight.shape[1]),
        "critic_input": int(critic_weight.shape[1]),
    }
    actual = {
        "num_prop": num_prop,
        "actor_input": num_prop + priv_latent_dim,
        "critic_input": num_prop + num_priv,
    }
    if expected != actual:
        raise RuntimeError(
            f"Checkpoint metadata from {metadata['_source']} does not match model weights: "
            f"metadata={actual}, checkpoint={expected}"
        )

    return {
        "num_actor_obs": num_prop,
        "num_critic_obs": num_prop,
        "num_actions": int(state_dict["std"].numel()),
        "actor_hidden_dims": list(policy_cfg["actor_hidden_dims"]),
        "critic_hidden_dims": list(policy_cfg["critic_hidden_dims"]),
        "leg_control_head_hidden_dims": list(policy_cfg["leg_control_head_hidden_dims"]),
        "arm_control_head_hidden_dims": list(policy_cfg["arm_control_head_hidden_dims"]),
        "priv_encoder_dims": priv_encoder_dims,
        "activation": policy_cfg["activation"],
        "num_leg_actions": int(policy_cfg["num_leg_actions"]),
        "num_arm_actions": int(policy_cfg["num_arm_actions"]),
        "adaptive_arm_gains": bool(policy_cfg["adaptive_arm_gains"]),
        "adaptive_arm_gains_scale": float(policy_cfg["adaptive_arm_gains_scale"]),
        "num_priv": num_priv,
        "num_hist": num_hist,
        "num_prop": num_prop,
        "output_tanh": bool(policy_cfg["output_tanh"]),
    }


def load_policy_from_checkpoint(ckpt_path: str, device):
    from gr00t.rl.envs.base_task.b2z1_command_base import _B2Z1LowLevelPolicy

    ckpt = torch.load(ckpt_path, map_location=device)
    metadata = _load_run_metadata_for_checkpoint(ckpt_path)
    actor_critic_kwargs = _actor_critic_kwargs_from_metadata(metadata, ckpt)

    policy_cfg = {
        "activation": actor_critic_kwargs["activation"],
        "num_proprio": int(actor_critic_kwargs["num_prop"]),
        "num_priv": int(actor_critic_kwargs["num_priv"]),
        "history_len": int(actor_critic_kwargs["num_hist"]),
        "priv_encoder_dims": list(actor_critic_kwargs["priv_encoder_dims"]),
        "actor_hidden_dims": list(actor_critic_kwargs["actor_hidden_dims"]),
        "leg_control_head_hidden_dims": list(actor_critic_kwargs["leg_control_head_hidden_dims"]),
        "arm_control_head_hidden_dims": list(actor_critic_kwargs["arm_control_head_hidden_dims"]),
        "num_leg_actions": int(actor_critic_kwargs["num_leg_actions"]),
        "num_arm_actions": int(actor_critic_kwargs["num_arm_actions"]),
        "output_tanh": bool(actor_critic_kwargs["output_tanh"]),
        "latent_mode": "history",
    }
    policy = _B2Z1LowLevelPolicy(policy_cfg).to(device)
    incompatible = policy.load_state_dict(ckpt["model_state_dict"], strict=False)
    missing_actor = [key for key in incompatible.missing_keys if key.startswith("actor.")]
    if missing_actor:
        raise RuntimeError(f"Checkpoint is missing actor weights: {missing_actor}")
    policy.eval()
    return policy
