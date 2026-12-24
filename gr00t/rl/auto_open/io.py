"""AutoOpen simulation provenance snapshots."""

import json
import subprocess
import sys
from pathlib import Path

import torch

from gr00t.rl.simulator.isaacsim.asset_provenance import (
    asset_stage_snapshot,
)

# Door-specific alias for the shared asset provenance snapshot function.
door_asset_stage_snapshot = asset_stage_snapshot

SCRIPT_ROOT = Path(__file__).resolve().parents[1]


def standard_simulation_provenance(args, runner, base_seed):
    """Build reproducibility metadata without changing simulator state."""
    from gr00t.rl.data_collection.recording import file_sha256
    from gr00t.rl.data_collection.schema import DEFAULT_EE_RECORDING_MODE, ee_recording_metadata
    from legged_gym.utils.isaaclab_app import renderer_feature_settings_snapshot

    repo = SCRIPT_ROOT.parent.parent

    def git(*git_args):
        try:
            return subprocess.check_output(
                ("git", *git_args), cwd=repo, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    def hashed(path):
        if path is None:
            return None
        path = Path(path)
        return {"path": str(path), "sha256": file_sha256(path)} if path.is_file() else None

    try:
        import omni.kit.app

        isaac_sim_version = str(omni.kit.app.get_app().get_app_version())
    except Exception:
        isaac_sim_version = "unknown"
    try:
        driver_version = subprocess.check_output(
            ("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        driver_version = "unknown"

    robot_spawn = runner.env.cfg.robot.spawn
    robot_props = robot_spawn.articulation_props
    collision_props = robot_spawn.collision_props
    rigid_props = robot_spawn.rigid_props
    sim_cfg = runner.env.cfg.sim
    physx_cfg = sim_cfg.physx
    episode_camera_paths = getattr(args, "episode_camera_config_paths", {})
    camera_value = episode_camera_paths.get(int(base_seed), args.rgb_camera_config)
    camera_path = None if camera_value is None else Path(camera_value)
    nominal_camera_value = getattr(args, "nominal_rgb_camera_config", None)
    nominal_camera_path = None if nominal_camera_value is None else Path(nominal_camera_value)
    door_source = repo / "gr00t" / "rl" / "isaac_utils" / "playground" / "env_rand" / "door.py"
    camera_configuration = (
        {"audit_only": True}
        if camera_path is None
        else json.loads(camera_path.read_text(encoding="utf-8"))
    )
    return {
        "collector": "auto_open_standard_sidecar",
        "control_source_annotation_version": 1,
        **ee_recording_metadata(getattr(args, "ee_recording_mode", DEFAULT_EE_RECORDING_MODE)),
        "repository_commit": git("rev-parse", "HEAD"),
        "repository_dirty": bool(git("status", "--porcelain")),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "nvidia_driver_version": driver_version,
        "isaac_sim_version": isaac_sim_version,
        "scene_id": "door_open_b2z1_autoopen",
        "robot_asset": hashed(args.robot_usd_path),
        "arm_appearance": getattr(args, "arm_appearances", {}).get(int(base_seed)),
        "basket_appearance": getattr(args, "basket_appearances", {}).get(int(base_seed)),
        "door_asset": {
            "kind": "procedural_usd_stage",
            "generator_source": hashed(door_source),
            "episode_stage_snapshots": "stored in provenance.episodes.*.door_asset",
        },
        "checkpoint": hashed(args.ckpt_path),
        "run_metadata": hashed(args.run_metadata_path),
        "camera_config": hashed(camera_path),
        "nominal_camera_config": hashed(nominal_camera_path),
        "camera_calibration_id": (None if camera_path is None else file_sha256(camera_path)),
        "camera_mount_randomization": getattr(args, "camera_mount_randomizations", {}).get(
            int(base_seed), args.camera_mount_randomization
        ),
        "camera_mode": args.collection_camera_mode,
        "camera_configuration": camera_configuration,
        "camera_rotation_convention": {
            "input": "roll_pitch_yaw_radians_relative_to_parent_body",
            "composition": "q = qz(yaw) * qy(pitch) * qx(roll)",
            "runtime_quaternion_order": "wxyz",
            "dataset_pose_quaternion_order": "xyzw",
        },
        "camera_rendering": {
            "profile": "shared_replay_balanced",
            "effective_settings": renderer_feature_settings_snapshot() if camera_path is not None else {},
            "renderer": "RTX",
            "color_output": "RGB_uint8_sRGB",
            "exposure": "Isaac Sim renderer default; no per-camera override",
            "reflections": bool(args.rtx_reflections),
            "translucency": bool(args.rtx_translucency),
            "subsurface_scattering": bool(args.rtx_subsurface_scattering),
            "caustics": bool(args.rtx_caustics),
            "indirect_diffuse": bool(args.rtx_indirect_diffuse),
            "ambient_occlusion": bool(args.rtx_ambient_occlusion),
            "direct_lighting_samples_per_pixel": int(args.rtx_direct_lighting_spp),
            "reflection_samples_per_pixel": int(args.rtx_reflections_spp),
        },
        "physics_dt_s": float(runner.env.physics_dt),
        "control_dt_s": float(runner.env.dt),
        "decimation": int(runner.env.cfg.decimation),
        "solver_position_iterations": int(
            getattr(robot_props, "solver_position_iteration_count", 0)
        ),
        "solver_velocity_iterations": int(
            getattr(robot_props, "solver_velocity_iteration_count", 0)
        ),
        "ccd_enabled": bool(getattr(robot_props, "enable_ccd", False)),
        "self_collisions_enabled": bool(robot_props.enabled_self_collisions),
        "gravity_m_s2": list(sim_cfg.gravity),
        "physx_scene": {
            name: getattr(physx_cfg, name, None)
            for name in (
                "solver_type",
                "max_position_iteration_count",
                "max_velocity_iteration_count",
                "bounce_threshold_velocity",
                "friction_offset_threshold",
                "friction_correlation_distance",
                "enable_stabilization",
                "enable_enhanced_determinism",
                "gpu_max_num_partitions",
                "gpu_max_rigid_contact_count",
                "gpu_max_rigid_patch_count",
                "gpu_found_lost_pairs_capacity",
                "gpu_found_lost_aggregate_pairs_capacity",
                "gpu_total_aggregate_pairs_capacity",
                "gpu_collision_stack_size",
                "gpu_heap_capacity",
                "gpu_temp_buffer_capacity",
            )
        },
        "robot_rigid_body": {
            name: getattr(rigid_props, name, None)
            for name in (
                "disable_gravity",
                "max_linear_velocity",
                "max_angular_velocity",
                "max_depenetration_velocity",
                "enable_gyroscopic_forces",
            )
        },
        "robot_collision": {
            "contact_offset_m": getattr(collision_props, "contact_offset", None),
            "rest_offset_m": getattr(collision_props, "rest_offset", None),
            "source": "robot_asset collider subtree",
        },
        "seed_start": int(base_seed),
        "randomization": "DoorSpawner metadata recorded per episode",
        "control_backend": "B2Z1 low-level policy plus AutoOpen FSM",
        "arm_dynamics": getattr(runner.env, "arm_dynamics", None),
        "rendering": (
            "disabled for audit-only collection"
            if camera_path is None
            else "RTX headless, two DATA_STANARD.md RGB sensors at 50 Hz"
        ),
    }
