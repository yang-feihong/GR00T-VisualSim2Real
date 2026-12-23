"""Task-specific acceptance and shared-format dataset output for pick episodes."""

import json
from pathlib import Path

import numpy as np
import torch

from gr00t.rl.data_collection.ee_commands import (
    ACTION_SEMANTICS_VERSION, LEGACY_ACTION_SEMANTICS_VERSION, action_semantics_metadata, action_audit_reasons,
)

from gr00t.rl.data_collection.schema import ee_recording_metadata, read_ee_recording_mode
from gr00t.rl.data_collection.episode import EpisodeData
from gr00t.rl.pick.retention import HOLD_FRAMES


def scene_descriptor_path(run):
    """Scene configuration is distinct from the shared episode manifest."""
    run = Path(run)
    current = run / "scene.json"
    return current if current.exists() else run / "episode.json"


def episode_dataset_root(run):
    """Resolve both standard shards and previously recorded episode datasets."""
    run = Path(run)
    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    recorded = summary.get("data_collection", {}).get("dataset")
    if recorded:
        path = Path(recorded)
        if path.is_absolute():
            return path
        if (run / path).is_dir():
            return run / path
        if path.is_dir():
            return path
    return run / "dataset"


def pick_acceptance_reasons(record, summary, initial_checks, *, episode=None):
    state, action = record["observation_state"], record["action"]
    reasons = []
    if summary.get("result", {}).get("requested_terminal_stage", "SUCCESS") != "SUCCESS":
        reasons.append("debug_partial_workflow_not_full_grasp")
    if summary.get('termination_reason') == 'manual_abort':
        reasons.append('manual_abort')
    elif not summary["success"]:
        reasons.append(f"task_failed:{summary.get('failure')}")
    if not initial_checks["accepted"]:
        reasons.append("initial_state_admission_failed")
    frames = len(state)
    if state.shape != (frames, 58) or action.shape != (frames, 25) or not frames:
        reasons.append("invalid_training_shapes_or_empty")
    if not bool(torch.isfinite(state).all() & torch.isfinite(action).all()):
        reasons.append("non_finite_training_values")
    if len(record["stages"]) != frames or len(record["post"]["root_states"]) != frames:
        reasons.append("raw_training_frame_count_mismatch")
    if not frames:
        return reasons
    post = record["post"]
    from gr00t.rl.pick.task_config import MIDDLE_PRESET, places_object

    placing = episode is not None and places_object(episode)
    held = placing and episode.get("pick_operation") == "place_only"
    lift = [i for i, stage in enumerate(record["stages"]) if stage == "LIFT_OBJECT"]
    terminal = lift[-1] if placing and lift else frames - 1
    if held:
        approach = [i for i, stage in enumerate(record["stages"]) if stage == "APPROACH_OBJECT"]
        terminal = approach[-1] if approach else -1
        if not approach or approach[0] != 0:
            reasons.append("missing_held_approach")
        if initial_checks.get("held_streak", 0) < HOLD_FRAMES:
            reasons.append("missing_initial_held_window")
        if any(stage in record["stages"] for stage in ("MOVE_TO_GRASP", "PREPARE_BASKET", "AXIAL_INSERT", "GRASP_OBJECT", "LIFT_OBJECT", "TRANSFER_PRESET")):
            reasons.append("unexpected_pickup_during_place_only")
        if terminal >= 0 and not bool(post.get("object_gripper_contact", torch.zeros(frames))[terminal]):
            reasons.append("object_not_held_at_approach_arrival")
    elif terminal < HOLD_FRAMES - 1 or record["stages"][terminal - HOLD_FRAMES + 1:terminal + 1] != ["LIFT_OBJECT"] * HOLD_FRAMES:
        reasons.append("missing_terminal_lift_hold_window")
    else:
        window = slice(terminal - HOLD_FRAMES + 1, terminal + 1)
        if 'object_gripper_contact' not in post or 'object_support_contact' not in post:
            reasons.append('missing_target_contact_evidence')
        else:
            if not bool(post['object_gripper_contact'][window].all()):
                reasons.append('missing_continuous_object_gripper_contact')
            if bool(post['object_support_contact'][window].any()):
                reasons.append('object_contacted_original_support_during_hold')
    if placing:
        cursor = 0
        pickup = ["APPROACH_OBJECT"]
        if episode.get("task_type") == "pick_basket":
            pickup.append("PREPARE_BASKET")
        pickup += [
            "MOVE_TO_GRASP",
            "AXIAL_INSERT",
            "GRASP_OBJECT",
            "LIFT_OBJECT",
        ]
        for stage in ([] if held else pickup):
            indices = [i for i in range(cursor, terminal + 1) if record["stages"][i] == stage]
            if not indices:
                reasons.append("missing_pick_place_stage:" + stage)
                break
            cursor = indices[0] + 1
        required = [
            "TRANSFER_PRESET",
            "MOVE_TO_PLACE",
            "RELEASE_OBJECT",
            "CLOSE_AFTER_PLACE",
            "CLEAR_FOR_RESET",
            "RETURN_MIDDLE",
        ]
        if held:
            required.remove("TRANSFER_PRESET")
        if episode.get("task_type") in ("pick_basket", "place_external") and not summary.get("planning", {}).get(
            "place", {}
        ).get("placement_top_down", False):
            required.insert(required.index("CLOSE_AFTER_PLACE"), "RETRACT_AFTER_PLACE")
        cursor = terminal + 1
        for stage in required:
            indices = [i for i in range(cursor, frames) if record["stages"][i] == stage]
            if not indices:
                reasons.append("missing_pick_place_stage:" + stage)
                break
            cursor = indices[-1] + 1
        if record["stages"][-10:] != ["RETURN_MIDDLE"] * 10:
            reasons.append("missing_terminal_middle_return_window")
        middle = state.new_tensor(MIDDLE_PRESET)
        if bool(((state[-1, :6] - middle).abs() >= 0.05).any()):
            reasons.append("actual_arm_not_returned_to_middle")
        if float(state[-1, 12].abs()) >= 0.05:
            reasons.append("empty_gripper_not_closed")
        placed = (
            summary.get("acceptance_diagnostics", {})
            .get("RETURN_MIDDLE", {})
            .get("placed_on_intended_support", {})
        )
        if not placed.get("current") or placed.get("current_streak", 0) < 10:
            reasons.append("missing_final_physical_placement_acceptance")
    return sorted(set(reasons))


def build_episode(
    episode,
    record,
    summary,
    initial_checks,
    *,
    staged_videos=None,
    contact_audit=None,
    planning_records=(),
):
    from gr00t.rl.pick.collection import PickEpisodeCollector

    reasons = pick_acceptance_reasons(record, summary, initial_checks, episode=episode)
    mode = read_ee_recording_mode(record)
    if "ee_recording_mode" in summary and read_ee_recording_mode(summary) != mode:
        raise ValueError("mixed ee_recording_mode in pick record and summary")
    ee_metadata = ee_recording_metadata(mode)
    action_version = record.get("action_semantics_version", LEGACY_ACTION_SEMANTICS_VERSION)
    ee_metadata.update(action_semantics_metadata(action_version))
    frames = len(record["observation_state"])
    videos = staged_videos or {}
    camera_mode = summary.get("camera_mode", "dual" if videos else "none")
    pre, post = record["pre"], record["post"]
    arm, b2 = record["arm_joint_ids"], record["b2_joint_ids"]
    raw = {
        "frame_index": np.arange(frames),
        "sim_time_ns": np.rint(np.asarray(record["sim_times"]) * 1e9).astype(np.int64),
        "task_stage": record["stages"],
        "root_position_world": pre["root_states"][:, :3],
        "root_quaternion_xyzw": pre["root_states"][:, [4, 5, 6, 3]],
        "root_linear_velocity_world": pre["root_states"][:, 7:10],
        "root_angular_velocity_world": pre["root_states"][:, 10:13],
        "all_joint_position": pre["dof_pos"],
        "all_joint_velocity": pre["dof_vel"],
        "arm_joint_position": pre["dof_pos"][:, arm],
        "arm_joint_velocity": record["observation_state"][:, 6:12],
        "physx_arm_joint_velocity": pre["dof_vel"][:, arm],
        "b2_joint_position": pre["dof_pos"][:, b2],
        "b2_joint_velocity": pre["dof_vel"][:, b2],
        "gripper_feedback": pre["dof_pos"][:, record["gripper_joint_id"]],
        "ee_pose_world_xyzw": torch.cat((pre["ee_pos"], pre["ee_orn"][:, [1, 2, 3, 0]]), -1),
        "object_state_world": pre["object_state"],
        "distractor_states_world": pre["distractor_states"],
        "base_command_dispatched": post["base_command"],
        "arm_joint_target_dispatched": post["arm_position_target"],
        "gripper_target_dispatched": post["gripper_command"].flatten(),
        "post_root_state": post["root_states"],
        "post_all_joint_position": post["dof_pos"],
        "post_all_joint_velocity": post["dof_vel"],
        "post_ee_pose_world_xyzw": torch.cat((post["ee_pos"], post["ee_orn"][:, [1, 2, 3, 0]]), -1),
        "post_object_state_world": post["object_state"],
        "post_distractor_states_world": post["distractor_states"],
        **{"post_diagnostic." + key: value for key, value in post.items()
           if key not in PickEpisodeCollector.POST_KEYS},
        "object_finger_forces_world": post["object_finger_forces"],
        "object_finger_friction_forces_world": post["object_finger_friction_forces"],
        "object_finger_contact_points_world": post["object_finger_contact_points"],
        "robot_body_contact_forces_world": post["contact_forces_w"],
        **{key: post[key] for key in ('object_gripper_contact', 'object_support_contact') if key in post},
    }
    if action_version == ACTION_SEMANTICS_VERSION and "ee_goal_cart_world" in post and "ee_goal_orn_quat_world" in post:
        raw.update(
            ee_goal_cart_world=post["ee_goal_cart_world"],
            ee_goal_orn_quat_world=post["ee_goal_orn_quat_world"],
            ee_command_height_invariant=record["action"][:, 5:14],
            ee_control_height_invariant=record["action"][:, 16:25],
            arm_cartesian_command_active=~record["action"][:, 3:5].bool().any(dim=-1),
        )
    reasons.extend(action_audit_reasons(np.asarray(record["action"]), raw, action_version, ee_recording_mode=mode))
    reasons = sorted(set(reasons))
    target = episode["target_semantics"]
    description = f"Pick up the {target['object_category']} from the {target['support_category']}."
    if episode.get("pick_operation") == "place_only":
        description = f"Place the held {target['object_category']} on the {episode['external_support']['support_type']}."
    if episode.get("pick_operation") == "pick_place":
        destination = "basket" if episode.get("task_type") == "pick_external" else episode["external_support"]["support_type"]
        description = description[:-1] + f" and place it {'in' if destination == 'basket' else 'on'} the {destination}."
    return EpisodeData(
            episode_index=0, seed=int(episode["seed"]),
            observation_state=np.asarray(record["observation_state"]),
            action=np.asarray(record["action"]), images={}, raw_audit=raw,
            raw_contacts=record["contacts"], staged_videos=videos,
            image_frame_counts={name: frames for name in videos},
            camera_timing=record.get("camera_timing", ()),
            task={"kind": "object_pick", "description": description, "variant": episode.get("task_type", "pick_external").removeprefix("pick_"),
                  "operation": episode.get("pick_operation", "pick_only")},
            outcome={"execution_status": "finished", "task_success": summary.get("full_workflow_success", summary["success"])
                     if summary.get("result", {}).get("requested_terminal_stage", "SUCCESS") == "SUCCESS" else None,
                     "requested_terminal_stage": summary.get("result", {}).get("requested_terminal_stage", "SUCCESS"),
                     "terminal_success": summary["success"], "failure_reason": summary.get("failure"),
                     "failure_stage": summary.get("failed_stage"),
                     "failure_detected_stage": summary.get("failure_detected_stage"),
                     "failure_phase": summary.get("failure_phase")},
            planning=planning_records,
            diagnostics={"acceptance": summary["acceptance_diagnostics"],
                         "initialization": initial_checks},
            provenance={"scene": episode, "images_enabled": bool(videos), "camera_mode": camera_mode, "contact_audit": contact_audit or {},
                        "joint_names": record.get("joint_names", []),
                        "arm_joint_ids": record["arm_joint_ids"], "b2_joint_ids": record["b2_joint_ids"],
                        "gripper_joint_id": record["gripper_joint_id"],
                        "robot_body_names": record.get("robot_body_names", []),
                        "contact_body_names": record.get("contact_body_names", []),
                        "runtime_config": record.get("runtime_config", {}), **ee_metadata},
        acceptance_reasons=reasons,
    )


def load_control_record(run, *, map_location="cpu"):
    """Runtime adapter over the common reader; PT is read-only historical support."""
    from gr00t.rl.data_collection.episode import EpisodeReader
    run = Path(run)
    root = episode_dataset_root(run)
    if not (root / "episodes/episode_000000/manifest.json").exists():
        return torch.load(run / "control_record.pt", map_location=map_location, weights_only=False)
    reader = EpisodeReader(root)
    raw, execution = reader.table("states"), reader.execution()
    def tensor(value):
        return torch.as_tensor(value, device=map_location)
    def state(post=False):
        prefix = "post_" if post else ""
        root = raw["post_root_state"] if post else np.concatenate((
            raw["root_position_world"], raw["root_quaternion_xyzw"][:, [3, 0, 1, 2]],
            raw["root_linear_velocity_world"], raw["root_angular_velocity_world"]), axis=-1)
        pose = raw[prefix + "ee_pose_world_xyzw"]
        return {"root_states": tensor(root), "dof_pos": tensor(raw[prefix + "all_joint_position"]),
                "dof_vel": tensor(raw[prefix + "all_joint_velocity"]),
                "ee_pos": tensor(pose[:, :3]), "ee_orn": tensor(pose[:, [6, 3, 4, 5]]),
                "object_state": tensor(raw[prefix + "object_state_world"]),
                "distractor_states": tensor(raw[prefix + "distractor_states_world"])}
    pre, post = state(), state(True)
    for runtime, channel in {"base_command": "base_command_dispatched",
        "arm_position_target": "arm_joint_target_dispatched", "gripper_command": "gripper_target_dispatched",
        "object_finger_forces": "object_finger_forces_world", "object_finger_friction_forces": "object_finger_friction_forces_world",
        "object_finger_contact_points": "object_finger_contact_points_world", "contact_forces_w": "robot_body_contact_forces_world",
        "ee_goal_cart_world": "ee_goal_cart_world", "ee_goal_orn_quat_world": "ee_goal_orn_quat_world"}.items():
        if channel in raw:
            post[runtime] = tensor(raw[channel]).reshape(-1, 1) if runtime == "gripper_command" else tensor(raw[channel])
    for key in ('object_gripper_contact', 'object_support_contact'):
        if key in raw:
            post[key] = tensor(raw[key])
    post.update({key.split(".", 1)[1]: tensor(value) for key, value in raw.items()
                 if key.startswith("post_diagnostic.")})
    provenance = reader.provenance()
    for key in ("arm_joint_ids", "b2_joint_ids"):
        provenance[key] = tensor(provenance[key]).long()
    return {**provenance, "pre": pre, "post": post, **{key: tensor(v) for key, v in execution.items()},
            "stages": raw["task_stage"].tolist(), "sim_times": (raw["sim_time_ns"] / 1e9).tolist(),
            "contacts": __import__("pyarrow.parquet", fromlist=["read_table"]).read_table(
                root / reader.manifest["files"]["contacts"]).to_pylist()}


def load_collision_model(run):
    from gr00t.rl.data_collection.episode import EpisodeReader
    root = episode_dataset_root(run)
    if (root / "episodes/episode_000000/manifest.json").exists():
        model = EpisodeReader(root).records("diagnostics")["geometry"]
        def tensors(value):
            if isinstance(value, np.ndarray):
                return torch.as_tensor(value)
            if isinstance(value, dict):
                return {key: tensors(item) for key, item in value.items()}
            if isinstance(value, list):
                return [tensors(item) for item in value]
            return value
        return tensors(model)
    return torch.load(Path(run) / "collision_model.pt", map_location="cpu", weights_only=False)
