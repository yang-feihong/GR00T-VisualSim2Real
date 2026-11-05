"""Inspect recorded approach commands, physical camera gaze, and debug video integrity."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gr00t.rl.auto_open.planning_geometry import _quat_rotate


def inspect_control_record(run, *, mosaic_times_s=()):
    """Inspect the same per-episode batch record consumed by official replay."""
    from collections import Counter

    summary = json.loads((run / "summary.json").read_text())
    record = torch.load(run / "control_record.pt", map_location="cpu", weights_only=False)
    peaks = {}
    for row in record["contacts"]:
        a, b = row["body_a_path"], row["body_b_path"]
        if any("foot" in path.lower() for path in (a, b)):
            continue
        pair = tuple(sorted((a, b)))
        if pair not in peaks or row["max_contact_force"] > peaks[pair]["max_contact_force"]:
            peaks[pair] = row
    report = {
        "seed": summary["seed"],
        "success": summary["success"],
        "failure": summary.get("failure"),
        "failed_stage": summary.get("failed_stage"),
        "stage_frames": dict(Counter(record["stages"])),
        "nonfoot_contact_pair_peaks": sorted(
            peaks.values(), key=lambda row: row["max_contact_force"], reverse=True
        )[:20],
        "final_object_height_m": float(record["post"]["object_state"][-1, 2]),
        "minimum_base_height_m": float(record["post"]["root_states"][:, 2].min()),
        "stage_metrics": recorded_stage_metrics(record),
        "terminal_blockers": {
            key: value
            for key, value in summary.get("acceptance_diagnostics", {})
            .get(summary.get("failed_stage"), {})
            .items()
            if value.get("observed") and not value.get("current")
        },
    }
    mosaic = run.parents[2] / "six_camera_mosaics" / f"seed{summary['seed']}_six_camera_mosaic.mp4"
    if mosaic.is_file():
        capture = cv2.VideoCapture(str(mosaic))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if count != len(record["observation_state"]) or fps <= 0:
            raise ValueError(f"Mosaic frame count/rate disagrees with the control record: {mosaic}")
        times = mosaic_times_s or (0, count / fps / 2, (count - 1) / fps)
        try:
            for seconds in times:
                if not np.isfinite(seconds) or not 0 <= seconds < count / fps:
                    raise ValueError(f"Mosaic time is outside the recording: {seconds}")
                capture.set(cv2.CAP_PROP_POS_FRAMES, round(seconds * fps))
                ok, frame = capture.read()
                if not ok or frame.std() < 1:
                    raise RuntimeError(f"Blank/undecodable mosaic frame at {seconds}: {mosaic}")
                if mosaic_times_s:
                    output = run / f"mosaic_{seconds:.3f}s.png"
                    cv2.imwrite(str(output), frame)
                    report.setdefault("requested_mosaic_frames", {})[str(seconds)] = str(output)
            report["mosaic"] = {"frames": count, "fps": fps, "duration_s": count / fps}
        finally:
            capture.release()
    (run / "inspection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


def recorded_stage_metrics(record):
    """Summarize every recorded stage, without task-specific diagnostic exceptions."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    post = record["post"]
    p, q, obj = (post[key].to(device) for key in ("ee_pos", "ee_orn", "object_state"))
    inverse = q.clone()
    inverse[:, 1:] *= -1
    center = _quat_rotate(inverse, obj[:, :3] - p)
    force = post["object_finger_forces"].to(device).norm(dim=-1)
    jaw = post["dof_pos"][:, record["gripper_joint_id"]].to(device)
    error = (
        (p - post["ee_goal_cart_world"].to(device)).norm(dim=-1)
        if "ee_goal_cart_world" in post
        else None
    )
    metrics = {}
    roots = post.get("root_states")
    if roots is not None:
        roots = roots.to(device)
        w, x, y, z = roots[:, 3:7].unbind(-1)
        pitch = torch.rad2deg(torch.asin((2 * (w * y - z * x)).clamp(-1, 1)))
    for stage in dict.fromkeys(record["stages"]):
        rows = torch.tensor(
            [index for index, value in enumerate(record["stages"]) if value == stage], device=device
        )
        metrics[stage] = {
            "frames": len(rows),
            "finger_force_max_n": force[rows].amax(0).tolist(),
            "finger_force_last_n": force[rows[-1]].tolist(),
            "gripper_angle_last_rad": float(jaw[rows[-1]]),
            "gripper_angle_span_rad": float(jaw[rows].max() - jaw[rows].min()),
            "object_center_gripper_local_last_m": center[rows[-1]].tolist(),
            "object_center_gripper_local_min_m": center[rows].amin(0).tolist(),
            "object_center_gripper_local_max_m": center[rows].amax(0).tolist(),
            "ee_tracking_error_last_m": None if error is None else float(error[rows[-1]]),
            "ee_tracking_error_max_m": None if error is None else float(error[rows].max()),
            "object_position_first_m": obj[rows[0], :3].tolist(),
            "object_position_last_m": obj[rows[-1], :3].tolist(),
            "object_displacement_max_m": float(
                (obj[rows, :3] - obj[rows[0], :3]).norm(dim=-1).max()
            ),
        }
        if roots is not None:
            metrics[stage].update(
                body_height_first_last_m=roots[rows[[0, -1]], 2].tolist(),
                body_pitch_first_last_deg=pitch[rows[[0, -1]]].tolist(),
                body_pitch_min_max_deg=[float(pitch[rows].min()), float(pitch[rows].max())],
            )
    return metrics


def inspect_force_history(run, stage):
    """Export measured forces and object slip using the shared record's stage labels."""
    record = torch.load(run / "control_record.pt", map_location="cpu", weights_only=False)
    rows = [index for index, value in enumerate(record["stages"]) if value == stage]
    if not rows:
        raise ValueError(f"No recorded frames for stage: {stage}")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def values(key):
        return record["post"][key][rows].to(device)

    p, q, obj = (values(key) for key in ("ee_pos", "ee_orn", "object_state"))
    inverse = q.clone()
    inverse[:, 1:] *= -1
    center = _quat_rotate(inverse, obj[:, :3] - p)
    normal, friction = (
        values(key) for key in ("object_finger_forces", "object_finger_friction_forces")
    )
    report = {
        "stage": stage,
        "frames": rows,
        "force_convention": "forces on robot jaws, not forces on object",
        "object_position_world_m": obj[:, :3].tolist(),
        "object_orientation_world_wxyz": obj[:, 3:7].tolist(),
        "object_velocity_world_m_s": obj[:, 7:10].tolist(),
        "object_angular_velocity_world_rad_s": obj[:, 10:13].tolist(),
        "ee_position_world_m": p.tolist(),
        "ee_orientation_world_wxyz": q.tolist(),
        "object_center_gripper_local_m": center.tolist(),
        "contact_points_gripper_local_m": _quat_rotate(
            inverse[:, None], values("object_finger_contact_points") - p[:, None]
        ).tolist(),
        "normal_forces_world_n": normal.tolist(),
        "friction_forces_world_n": friction.tolist(),
        "normal_forces_gripper_local_n": _quat_rotate(inverse[:, None], normal).tolist(),
        "friction_forces_gripper_local_n": _quat_rotate(inverse[:, None], friction).tolist(),
        "jaw_angle_rad": values("dof_pos")[:, record["gripper_joint_id"]].tolist(),
    }
    for key in ("ee_goal_cart_world", "gripper_actuator_target", "gripper_contact_hold_active"):
        if key in record["post"]:
            report[key] = values(key).tolist()
    output = run / f"force_history_{stage}.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(output), "frames": len(rows)}), flush=True)
    return report


def inspect_trunk_transform(run):
    """Reconstruct the deployed transform from recorded pre-step trunk poses."""
    from legged_gym.utils.trunk_control_filter import TrunkControlFilter

    from gr00t.rl.auto_open.arm_model import read_arm_joint_limits
    from gr00t.rl.data_collection.auto_open_standard import CONTROL_DT
    from gr00t.rl.envs.door.b2z1_reset_geometry import b2z1_gripper_pose_and_jacobian
    from gr00t.rl.utils.b2z1_asset import ROBOT_URDF

    record = torch.load(run / "control_record.pt", map_location="cpu", weights_only=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    before, after = (
        {key: value.to(device) for key, value in record[phase].items()} for phase in ("pre", "post")
    )
    roots = before["root_states"]
    raw, raw_q = after["ee_goal_cart_world"], after["ee_goal_orn_quat_world"]
    selected = TrunkControlFilter()
    transformed = []
    for index in range(len(roots)):
        pose = roots[index : index + 1]
        p, _ = selected.control_target(
            index * CONTROL_DT,
            pose[:, :3],
            pose[:, 3:7],
            pose.new_zeros(1),
            raw[index : index + 1],
            raw_q[index : index + 1],
        )
        transformed.append(p)
    transformed = torch.cat(transformed)
    fk, _, _ = b2z1_gripper_pose_and_jacobian(
        roots[:, :3], roots[:, [4, 5, 6, 3]], after["arm_position_target"]
    )
    actual = after["ee_pos"]
    arm = after["arm_position_target"]
    limits = arm.new_tensor(read_arm_joint_limits(ROBOT_URDF).copy())
    report = {
        "definition": "reconstructed_trunk_transform_not_recorded_effective_target",
        "limitations": "filter initialized at first control frame; warmup history unavailable; "
        "assumes plane terrain, height-invariant EE mode and one filter update per control tick",
        "frames": len(roots),
        "root_position_world_m": roots[:, :3].tolist(),
        "arm_actual_positions_rad": after["dof_pos"][:, record["arm_joint_ids"]].tolist(),
        "arm_target_positions_rad": arm.tolist(),
        "arm_target_joint_limit_margin_rad": torch.minimum(
            arm - limits[:, 0], limits[:, 1] - arm
        ).tolist(),
        "raw_ee_goal_world_m": raw.tolist(),
        "reconstructed_effective_ee_goal_world_m": transformed.tolist(),
        "arm_target_fk_pre_root_world_m": fk.tolist(),
        "actual_ee_post_world_m": actual.tolist(),
        "trunk_transform_offset_world_m": (transformed - raw).tolist(),
        "arm_target_fk_minus_effective_world_m": (fk - transformed).tolist(),
        "actual_minus_effective_world_m": (actual - transformed).tolist(),
    }
    output = run / "trunk_transform_inspection.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(output), "frames": len(roots)}), flush=True)
    return report


def terminal_inverse_preview(record, *, body_offsets=(0, -0.025, -0.05, -0.075, -0.1), seeds=512):
    """Math-only multi-start inverse; body hypotheses are not policy guarantees."""
    from gr00t.rl.auto_open.arm_model import read_arm_joint_limits
    from gr00t.rl.auto_open.pose_planning import solve_pose_grid
    from gr00t.rl.utils.b2z1_asset import ROBOT_URDF

    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = record["pre"]["root_states"][-1:].to(device)
    actual = record["pre"]["dof_pos"][-1:, record["arm_joint_ids"]].to(device)
    limits = root.new_tensor(read_arm_joint_limits(ROBOT_URDF).copy())
    sampled = torch.rand(
        seeds,
        6,
        device=root.device,
        dtype=root.dtype,
        generator=torch.Generator(device=root.device).manual_seed(7919),
    )
    joints = torch.cat(
        (
            actual,
            limits.mean(-1)[None],
            limits.sum(-1)[None] - actual,
            limits[:, 0] + sampled * (limits[:, 1] - limits[:, 0]),
        )
    )
    roots = root.expand(len(body_offsets), len(joints), 1, -1).clone()
    roots[..., 2] += root.new_tensor(body_offsets)[:, None, None]
    position = record["post"]["ee_goal_cart_world"][-1:].to(root)[:, None]
    orientation = record["post"]["ee_goal_orn_quat_world"][-1:].to(root)[:, None]
    result = solve_pose_grid(
        position,
        orientation,
        roots,
        joints[None, :, None].expand(len(body_offsets), -1, -1, -1),
        limits,
    )
    position_error = result.position_error[..., 0, 0, :].norm(dim=-1)
    orientation_error = 2 * result.orientation_error[..., 0, 0, :].norm(dim=-1).clamp_max(1).asin()
    good = (position_error <= 0.002) & (orientation_error <= 0.01)
    cost = position_error + 0.1 * orientation_error
    selected = torch.where(
        good.any(-1), cost.masked_fill(~good, torch.inf).argmin(-1), cost.argmin(-1)
    )
    rows = torch.arange(len(body_offsets), device=root.device)
    return {
        "definition": "deployed_gpu_inverse_no_gravity_multi_start_raw_terminal_goal",
        "not_a_body_policy_or_collision_feasibility_guarantee": True,
        "position_tolerance_m": 0.002,
        "orientation_tolerance_rad": 0.01,
        "joint_seed_count": len(joints),
        "selection": (
            "prefer_satisfying_both_tolerances_then_min_position_plus_0.1_times_orientation"
        ),
        "body_height_world_m": roots[:, 0, 0, 2].tolist(),
        "successful_seed_counts": good.sum(-1).tolist(),
        "minimum_position_error_any_seed_m": position_error.amin(-1).tolist(),
        "best_position_error_m": position_error[rows, selected].tolist(),
        "best_orientation_error_rad": orientation_error[rows, selected].tolist(),
        "selected_arm_joints_rad": result.arm_joint_positions[rows, selected, 0, 0].tolist(),
    }


def inspect_terminal_inverse(run):
    record = torch.load(run / "control_record.pt", map_location="cpu", weights_only=False)
    report = terminal_inverse_preview(record)
    (run / "terminal_inverse_inspection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


def inspect_goal_bounds(run, limits):
    """Audit supplied publication bounds against recorded effective EE goals."""
    record = torch.load(run / "control_record.pt", map_location="cpu", weights_only=False)
    goals = record["post"]["ee_goal_cart_local"]
    bounds = goals.new_tensor(limits).reshape(3, 2)
    violation = torch.maximum(bounds[:, 0] - goals, goals - bounds[:, 1]).clamp_min(0)
    outside = violation > 1e-5
    frames = torch.where(outside.any(-1))[0]
    report = {
        "frames": len(goals),
        "effective_goal_local_min_m": goals.amin(0).tolist(),
        "effective_goal_local_max_m": goals.amax(0).tolist(),
        "reference_limits_m": bounds.tolist(),
        "outside_frames_by_xyz": outside.sum(0).tolist(),
        "maximum_violation_by_xyz_m": violation.amax(0).tolist(),
        "first_outside_frame": None if not len(frames) else int(frames[0]),
        "first_outside_values": goals[frames[:10]].tolist(),
    }
    (run / "goal_bounds_inspection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


def inspect_floor_tracking(run):
    """Compare commanded and actual fixed-jaw collider heights on the GPU."""
    from gr00t.rl.pick.collision import ArmCollisionSamples

    keys = ("ee_pos", "ee_orn", "ee_goal_cart_world", "ee_goal_orn_quat_world")
    record = torch.load(run / "control_record.pt", map_location="cpu", weights_only=False)
    missing = [key for key in keys if key not in record["post"]]
    if missing:
        raise ValueError(f"Recording has no raw debug targets for this audit: {missing}")
    states = {key: record["post"][key].cuda() for key in keys}
    model = torch.load(run / "collision_model.pt", weights_only=False)
    collision = ArmCollisionSamples.__new__(ArmCollisionSamples)
    collision.gripper_surface = [points.cuda() for points in model["gripper_surface"]]
    fixed, _ = collision._gripper_local_surfaces(states["ee_pos"])

    def heights(position, quaternion):
        return (position[:, None, 2] + _quat_rotate(quaternion[:, None], fixed[None])[..., 2]).amin(
            -1
        )

    actual = heights(states["ee_pos"], states["ee_orn"])
    command = heights(states["ee_goal_cart_world"], states["ee_goal_orn_quat_world"])
    contact = torch.where(actual < 0)[0]
    first = None if not len(contact) else int(contact[0])
    report = {
        "frames": len(actual),
        "fixed_jaw_actual_min_world_z_m": float(actual.min()),
        "fixed_jaw_command_min_world_z_m": float(command.min()),
        "fixed_jaw_max_downward_tracking_error_m": float((command - actual).max()),
        "first_actual_below_world_z_zero_frame": first,
        "at_first_crossing": None
        if first is None
        else {
            "actual_collider_min_z_m": float(actual[first]),
            "command_collider_min_z_m": float(command[first]),
            "actual_ee_world_m": states["ee_pos"][first].tolist(),
            "command_ee_world_m": states["ee_goal_cart_world"][first].tolist(),
        },
    }
    (run / "floor_tracking_inspection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


def compare_recorded_runs(run, other, tolerance=1e-5):
    """Compare one seed across batch layouts, ignoring only inert distractor padding."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = [
        torch.load(path / "control_record.pt", map_location=device, weights_only=False)
        for path in (run, other)
    ]
    episodes = [json.loads((path / "episode.json").read_text()) for path in (run, other)]
    if episodes[0]["seed"] != episodes[1]["seed"]:
        raise ValueError("Batch independence comparison requires the same seed")
    count = min(len(record["observation_state"]) for record in records)
    differences = {}
    first_differences, initial_differences, first_nonzero = {}, {}, {}

    def difference(key, left, right):
        left, right = left[:count].double(), right[:count].double()
        if left.shape != right.shape:
            raise ValueError(f"Different data dimensions for {key}: {left.shape}, {right.shape}")
        if not left.numel():
            first_differences[key], initial_differences[key] = None, 0.0
            first_nonzero[key] = None
            return 0.0
        equal = (left == right) | (left.isnan() & right.isnan())
        delta = torch.where(equal, 0, (left - right).abs()).nan_to_num(nan=torch.inf)
        per_frame = delta.reshape(count, -1).amax(-1)
        failing = torch.where(per_frame > tolerance)[0]
        nonzero = torch.where(per_frame > 0)[0]
        first_nonzero[key] = None if not len(nonzero) else int(nonzero[0])
        first_differences[key] = None if not len(failing) else int(failing[0])
        initial_differences[key] = float(per_frame[0])
        return float(delta.max())

    for key in ("observation_state", "action"):
        differences[key] = difference(key, records[0][key], records[1][key])
    for phase in ("pre", "post"):
        for key in sorted(set(records[0][phase]) & set(records[1][phase])):
            left, right = (record[phase][key][:count] for record in records)
            if key == "distractor_states":
                slots = len(episodes[0].get("distractors", []))
                left, right = left[:, :slots], right[:, :slots]
            if key in ("root_states", "object_state", "distractor_states", "robot_body_state_w"):
                right = right.clone()
                flip = (left[..., 3:7] * right[..., 3:7]).sum(-1) < 0
                right[..., 3:7] = torch.where(flip[..., None], -right[..., 3:7], right[..., 3:7])
            if key in ("ee_orn", "ee_goal_orn_quat_world"):
                right = torch.where((left * right).sum(-1, keepdim=True) < 0, -right, right)
            field = f"{phase}.{key}"
            differences[field] = difference(field, left, right)
    descriptor_keys = (
        "seed",
        "scene_id",
        "asset",
        "object_position",
        "initial_arm_joints",
        "base_xy",
        "base_yaw",
        "station_xy",
        "station_yaw",
        "distractors",
    )
    metadata_equal = all(episodes[0].get(key) == episodes[1].get(key) for key in descriptor_keys)
    physical_components = {}
    for key, start, stop in (
        ("base_position_m", 0, 3),
        ("base_quaternion", 3, 7),
        ("base_linear_velocity_m_s", 7, 10),
        ("base_angular_velocity_rad_s", 10, 13),
    ):
        physical_components[key] = difference(
            key,
            records[0]["pre"]["root_states"][:, start:stop],
            records[1]["pre"]["root_states"][:, start:stop],
        )
    policy_trace = {}
    for key in ("lowlevel_policy_observation", "lowlevel_policy_action"):
        available = [key in record["post"] for record in records]
        detail = {"available_in_both_runs": all(available), "available_by_run": available}
        if all(available):
            field = f"post.{key}"
            frame = first_nonzero[field]
            detail.update(width=int(records[0]["post"][key].shape[-1]), first_nonzero_frame=frame)
            if frame is not None:
                left, right = [record["post"][key][frame].double() for record in records]
                delta = (left - right).abs().nan_to_num(nan=torch.inf)
                equal = (left == right) | (left.isnan() & right.isnan())
                indices = torch.where(~equal)[0]
                indices = indices[torch.argsort(delta[indices], descending=True)]
                detail["different_components"] = len(indices)
                detail["largest_first_frame_differences"] = [
                    {
                        "index": int(index),
                        "current": float(left[index]),
                        "other": float(right[index]),
                        "absolute_difference": float(delta[index]),
                    }
                    for index in indices[:16]
                ]
        policy_trace[key] = detail
    physics_substeps = {}
    for key in (
        "physics_substep_dof_pos",
        "physics_substep_dof_vel",
        "physics_substep_torque",
        "physics_substep_position_target",
    ):
        available = all(key in record["post"] for record in records)
        detail = {"available_in_both_runs": available}
        if available:
            frame = first_nonzero[f"post.{key}"]
            detail["first_nonzero_frame"] = frame
            if frame is not None:
                left, right = [record["post"][key][frame] for record in records]
                equal = (left == right) | (left.isnan() & right.isnan())
                substep = int(torch.where((~equal).any(-1))[0][0])
                detail.update(
                    first_nonzero_substep=substep,
                    different_joint_indices=torch.where(~equal[substep])[0].tolist(),
                    current_substep_values=left[substep].tolist(),
                    other_substep_values=right[substep].tolist(),
                )
        physics_substeps[key] = detail
    frame_counts = [len(record["observation_state"]) for record in records]
    stages_equal = records[0].get("stages") == records[1].get("stages")
    report = {
        "seed": episodes[0]["seed"],
        "compared_frames": count,
        "frame_counts": frame_counts,
        "stage_sequences_equal": stages_equal,
        "descriptors_equal": metadata_equal,
        "tolerance": tolerance,
        "maximum_absolute_difference_by_field": differences,
        "first_frame_exceeding_tolerance_by_field": first_differences,
        "first_nonzero_difference_by_field": first_nonzero,
        "initial_frame_absolute_difference_by_field": initial_differences,
        "base_component_differences": physical_components,
        "raw_policy_trace_comparison": policy_trace,
        "physics_substep_comparison": physics_substeps,
        "within_tolerance": metadata_equal
        and frame_counts[0] == frame_counts[1]
        and stages_equal
        and all(value <= tolerance for value in differences.values()),
        "other_run": str(other),
    }
    (run / "batch_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


def compare_initialization_probes(run, other):
    """Locate the first differing initialization physics substep, before task planning."""
    reports = [json.loads((path / "stability_probe.json").read_text()) for path in (run, other)]
    records = [
        torch.load(path / "stability_history.pt", map_location="cpu", weights_only=False)
        for path in (run, other)
    ]
    rows = []
    for seed in sorted(set(reports[0]["seeds"]) & set(reports[1]["seeds"])):
        indices = [report["seeds"].index(seed) for report in reports]
        first, initial = {}, {}
        for key in records[0]["initial"].keys() & records[1]["initial"].keys():
            left, right = [record["initial"][key][index] for record, index in zip(records, indices)]
            if left.shape == right.shape:
                initial[key] = bool(((left == right) | (left.isnan() & right.isnan())).all())
        for key in records[0].keys() & records[1].keys() - {"initial"}:
            left, right = [record[key][:, index] for record, index in zip(records, indices)]
            if key == "distractor_states":
                slots = min(left.shape[1], right.shape[1])
                left, right = left[:, :slots], right[:, :slots]
            equal = (
                (left == right) | (left.isnan() & right.isnan())
                if left.is_floating_point()
                else left == right
            )
            unequal = ~equal.reshape(len(left), -1).all(-1)
            frames = torch.where(unequal)[0]
            detail = None
            if len(frames):
                frame = int(frames[0])
                delta = (left[frame].double() - right[frame].double()).abs()
                detail = {"step": frame + 1, "maximum_absolute_difference": float(delta.max())}
                if key.startswith("physics_substep_"):
                    detail["substep"] = int(torch.where(~equal[frame].all(-1))[0][0])
            first[key] = detail
        prefix_keys = (
            "lowlevel_policy_observation",
            "lowlevel_policy_action",
            "physics_substep_dof_pos",
            "physics_substep_dof_vel",
            "physics_substep_torque",
            "physics_substep_position_target",
        )
        prefix = {}
        for key in prefix_keys:
            if all(key in record for record in records):
                left, right = [record[key][0, index] for record, index in zip(records, indices)]
                if key.startswith("physics_substep_"):
                    left, right = left[0], right[0]
                prefix[key] = bool(torch.equal(left, right))
        velocity = first.get("physics_substep_dof_vel")
        physics_first = (
            all(initial.get(key) for key in ("root_states", "dof_pos", "dof_vel", "object_state"))
            and len(prefix) == len(prefix_keys)
            and all(prefix.values())
            and velocity is not None
            and velocity["step"] == 1
            and velocity["substep"] > 0
        )
        rows.append(
            {
                "seed": seed,
                "initial_equal": initial,
                "first_difference_by_field": first,
                "first_policy_and_prephysics_substep_equal": prefix,
                "origin": "physics_substep_after_equal_inputs"
                if physics_first
                else "requires_further_analysis",
            }
        )
    result = {"current": str(run), "other": str(other), "episodes": rows}
    (run / "initialization_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return result


def compare_door_runs(run, other):
    """Locate exact first differences in standard door audit records, not just outcomes."""
    import pyarrow.parquet as pq

    def episodes(root):
        if (root / "meta/acceptance_report.json").is_file():
            return {root.name: root}
        return {
            path.parent.parent.name: path.parent.parent
            for path in root.glob("shards/episode-seed*/meta/acceptance_report.json")
        }

    current, reference = episodes(run), episodes(other)
    if not current or current.keys() != reference.keys():
        raise ValueError("Door comparisons require the same nonempty seed set")
    rows = []
    for name in sorted(current):
        tables, outcomes = [], []
        for root in (current[name], reference[name]):
            paths = list(root.glob("**/raw_audit/chunk-*/episode_*.parquet"))
            if len(paths) != 1:
                raise ValueError(f"Expected one raw audit for {root}, got {len(paths)}")
            tables.append(pq.read_table(paths[0]).to_pydict())
            outcomes.append(json.loads((root / "meta/acceptance_report.json").read_text()))
        count = min(len(table["frame_index"]) for table in tables)
        if count == 0:
            raise ValueError("Door audit has no control frames")
        first = {}
        for key in sorted(tables[0].keys() & tables[1].keys()):
            values = [np.asarray(table[key][:count]) for table in tables]
            if values[0].shape != values[1].shape:
                first[key] = {"shape_mismatch": [list(value.shape) for value in values]}
                continue
            equal = values[0] == values[1]
            numeric = all(value.dtype.kind in "bifu" for value in values)
            if numeric:
                equal |= np.isnan(values[0]) & np.isnan(values[1])
            indices = np.flatnonzero(~equal.reshape(count, -1).all(-1))
            if not len(indices):
                continue
            index = int(indices[0])
            detail = {"action_frame_index": index}
            if numeric:
                delta = np.where(
                    equal[index],
                    0,
                    np.abs(values[0][index].astype(float) - values[1][index].astype(float)),
                )
                detail["max_absolute_difference_at_first_frame"] = float(np.nanmax(delta))
                if key.startswith("physics_substep_"):
                    joints = len(tables[0]["all_joint_position"][0])
                    substeps = equal[index].reshape(-1, joints)
                    detail["first_different_substep_index"] = int(
                        np.flatnonzero(~substeps.all(-1))[0]
                    )
                if values[0][index].size <= 19:
                    detail.update(
                        current=values[0][index].tolist(),
                        reference=values[1][index].tolist(),
                    )
            else:
                detail.update(
                    current=values[0][index].tolist(), reference=values[1][index].tolist()
                )
            first[key] = detail
        rows.append(
            {
                "episode": name,
                "compared_frames": count,
                "frame_counts": [len(table["frame_index"]) for table in tables],
                "first_exact_difference": first,
                "fields_missing_in_reference": sorted(tables[0].keys() - tables[1].keys()),
                "outcomes_current_reference": outcomes,
            }
        )
    report = {"current": str(run), "reference": str(other), "episodes": rows}
    (run / "door_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mosaic-times-s", type=float, nargs="*", default=[])
    parser.add_argument("--floor-tracking", action="store_true")
    parser.add_argument("--force-stage", help="Export measured contact/force/slip history")
    parser.add_argument("--trunk-transform", action="store_true")
    parser.add_argument("--terminal-inverse", action="store_true")
    parser.add_argument("--compare-run", type=Path)
    parser.add_argument("--compare-initialization", type=Path)
    parser.add_argument("--compare-door-run", type=Path)
    parser.add_argument(
        "--goal-bounds",
        type=float,
        nargs=6,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
    )
    args = parser.parse_args()
    if args.compare_door_run is not None:
        compare_door_runs(args.run, args.compare_door_run)
    elif args.compare_initialization is not None:
        compare_initialization_probes(args.run, args.compare_initialization)
    elif args.terminal_inverse:
        inspect_terminal_inverse(args.run)
    elif args.trunk_transform:
        inspect_trunk_transform(args.run)
    elif args.force_stage is not None:
        inspect_force_history(args.run, args.force_stage)
    elif args.compare_run is not None:
        compare_recorded_runs(args.run, args.compare_run)
    elif args.goal_bounds is not None:
        inspect_goal_bounds(args.run, args.goal_bounds)
    elif args.floor_tracking:
        inspect_floor_tracking(args.run)
    else:
        inspect_control_record(args.run, mosaic_times_s=args.mosaic_times_s)


if __name__ == "__main__":
    main()
