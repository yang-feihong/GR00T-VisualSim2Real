"""Task-independent dataset aggregation and camera review exports."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Sequence
import numpy as np
from .recording import (_json_dump, StreamingVideoEncoder,
                        _verify_video, compose_six_camera_mosaic)
from .ee_commands import LEGACY_ACTION_SEMANTICS_VERSION, action_semantics_metadata
from gr00t.rl.simulator.isaacsim.asset_provenance import reference_asset_snapshots
from .schema import (CONTROL_HZ, SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS, DEFAULT_EE_RECORDING_MODE, camera_streams_for_mode,
                     read_ee_recording_mode, ee_recording_metadata)

def write_six_camera_mosaics(dataset_root: Path):
    """Build one labeled 3x2 review video for every six-camera debug episode."""
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("six-camera mosaics require PyAV") from exc
    dataset_root = Path(dataset_root)
    preferred_sources = (
        "door_world_diagnostic",
        "door_panel_diagnostic",
        "door_panel_top_diagnostic",
        "robot_top_diagnostic",
        "trunk_front",
        "wrist",
    )
    output_root = dataset_root / "six_camera_mosaics"
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = []
    preparation_rejections = []

    for episode_root in sorted((dataset_root / "shards").glob("episode-seed*")):
        try:
            seed = int(episode_root.name.removeprefix("episode-seed"))
        except ValueError as exc:
            raise ValueError(f"invalid episode shard name: {episode_root.name}") from exc
        candidates = (episode_root / "videos", episode_root / "quarantine" / "videos")
        info = json.loads((episode_root / "meta/info.json").read_text())
        task_kind = info.get("task_type", "door")
        from gr00t.rl.data_collection.schema import diagnostic_view_label
        streams = camera_streams_for_mode("six", task_kind=task_kind)
        names = (
            preferred_sources
            if task_kind == "door"
            else (
                "robot_rear_diagnostic",
                "object_side_diagnostic",
                "object_top_diagnostic",
                "robot_top_diagnostic",
                "base_0_rgb",
                "left_wrist_0_rgb",
            )
        )
        camera_rows = [(name, streams[name]["key"]) for name in names]
        video_root = next((path for path in candidates if path.is_dir()), None)
        if video_root is None:
            if info.get("physics_started") is False:
                preparation_rejections.append(seed)
                continue
            raise FileNotFoundError(f"seed {seed} has no six-camera video directory")

        input_paths = []
        for _, camera_key in camera_rows:
            matches = sorted((video_root / camera_key).glob("chunk-*/episode_*.mp4"))
            if len(matches) != 1:
                raise ValueError(f"seed {seed} camera {camera_key} has {len(matches)} videos")
            input_paths.append(matches[0])

        containers = [av.open(str(path), mode="r") for path in input_paths]
        try:
            video_streams = [container.streams.video[0] for container in containers]
            rates = [float(stream.average_rate) for stream in video_streams]
            if any(abs(rate - CONTROL_HZ) > 1.0e-6 for rate in rates):
                raise ValueError(f"seed {seed} camera rates are not {CONTROL_HZ} Hz: {rates}")
            decoders = [
                iter(container.decode(stream))
                for container, stream in zip(containers, video_streams)
            ]
            output_path = output_root / f"seed{seed}_six_camera_mosaic.mp4"
            pending_path = output_path.with_suffix(".pending.mp4")
            pending_path.unlink(missing_ok=True)
            encoder = StreamingVideoEncoder(
                pending_path,
                (720, 1440, 3),
                codec_options={"crf": "23", "threads": "4", "preset": "veryfast"},
            )
            frame_count = 0
            try:
                while True:
                    decoded = []
                    ended = []
                    for decoder in decoders:
                        try:
                            decoded.append(next(decoder))
                            ended.append(False)
                        except StopIteration:
                            decoded.append(None)
                            ended.append(True)
                    if all(ended):
                        break
                    if any(ended):
                        raise ValueError(f"seed {seed} camera videos have unequal lengths")

                    mosaic = compose_six_camera_mosaic(
                        (
                            (
                                diagnostic_view_label(label, task_kind),
                                frame.to_ndarray(format="rgb24"),
                            )
                            for (label, _), frame in zip(camera_rows, decoded)
                        ),
                        seed=seed,
                        frame_index=frame_count,
                    )
                    encoder.append(mosaic)
                    frame_count += 1
            finally:
                encoder.close()
            _verify_video(pending_path, (720, 1440, 3), frame_count)
            pending_path.replace(output_path)
        finally:
            for container in containers:
                container.close()

        manifest.append(
            {
                "seed": seed,
                "frames": frame_count,
                "fps": CONTROL_HZ,
                "layout": "3x2",
                "path": str(output_path.relative_to(dataset_root)),
                "cameras": [name for name, _ in camera_rows],
                "frame_index_base": 0,
                "frame_identifier": "seed + camera label + frame index",
            }
        )

    if not manifest and not preparation_rejections:
        raise ValueError(f"no episode shards found under {dataset_root}")
    result = {"episodes": manifest}
    if preparation_rejections:
        result["prephysics_rejected_seeds_without_video"] = preparation_rejections
    _json_dump(output_root / "manifest.json", result)
    return manifest



def aggregate_standard_shards(
    root: Path,
    seeds: Sequence[int],
    *,
    camera_mount_position_noise_m: float,
    camera_mount_rotation_noise_deg: float,
    collection_wall_time_s: int,
    camera_focal_scale_noise_fraction: float = 0.0,
    camera_principal_point_noise_px: float = 0.0,
    camera_distortion_noise_fraction: float = 0.0,
    task_name: str = "auto_open",
):
    """Write dataset-level delivery reports for per-episode shards."""
    root = Path(root)
    shard_rows = []
    episode_rows = []
    quarantine = []
    exceptions = []
    recording_modes = set()
    action_versions = set()
    empty_action_versions = set()
    for seed in seeds:
        name = f"episode-seed{int(seed)}"
        report_path = root / "shards" / name / "meta" / "acceptance_report.json"
        if not report_path.is_file():
            raise FileNotFoundError(f"missing shard acceptance report: {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("schema_version") not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"unexpected schema version in {report_path}")
        recording_modes.add(read_ee_recording_mode(report))
        if len(recording_modes) > 1:
            raise ValueError("mixed ee_recording_mode across dataset shards")
        episodes = report.get("episodes", [])
        if len(episodes) != 1 or int(episodes[0].get("seed", -1)) != int(seed):
            raise ValueError(f"shard report does not uniquely describe seed {seed}")
        version = report.get("action_semantics_version", LEGACY_ACTION_SEMANTICS_VERSION)
        if episodes[0].get("frames") == 0 and not episodes[0].get("accepted"):
            # Rejections with no control frames contain no actions to mix.
            # Older producers stamped their default version on these shards.
            empty_action_versions.add(version)
        else:
            action_versions.add(version)
        if len(action_versions) > 1:
            raise ValueError("mixed action_semantics_version across dataset shards")
        shard_rows.append(
            {
                "name": name,
                "path": f"shards/{name}",
                "acceptance_report": f"shards/{name}/meta/acceptance_report.json",
                "accepted": bool(episodes[0].get("accepted")),
            }
        )
        episode_rows.extend(episodes)
        quarantine.extend(reference_asset_snapshots(
            row, path=f"shards/{name}/meta/acceptance_report.json",
            pointer_prefix=f"/quarantine/{index}/provenance",
            reference_prefix=f"shards/{name}")
            for index, row in enumerate(report.get("quarantine", [])))
        exceptions.extend(report.get("exceptions", []))
        exceptions.extend(episodes[0].get("exceptions", []))

    if not action_versions and len(empty_action_versions) == 1:
        action_versions = empty_action_versions
    ee_metadata = ee_recording_metadata(next(iter(recording_modes), DEFAULT_EE_RECORDING_MODE))
    ee_metadata.update(action_semantics_metadata(next(iter(action_versions), LEGACY_ACTION_SEMANTICS_VERSION)))
    reason_counts = {}
    for row in episode_rows:
        for reason in row.get("reasons", []):
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    stage_values = {}
    for row in episode_rows:
        for stage, value in row.get("stage_duration_s", {}).items():
            stage_values.setdefault(stage, []).append(float(value))
    stage_summary = {
        stage: {
            "episodes": len(values),
            "min_s": min(values),
            "median_s": float(np.median(values)),
            "max_s": max(values),
        }
        for stage, values in stage_values.items()
    }
    accepted = sum(bool(row.get("accepted")) for row in episode_rows)
    total_frames = sum(int(row.get("frames", row.get("length", 0))) for row in episode_rows)
    delivery_metrics = {
        "total_frames": total_frames,
        "nominal_hz": CONTROL_HZ,
        "max_sim_tick_jitter_ns": max(
            (int(row.get("timing", {}).get("max_sim_tick_jitter_ns", 0)) for row in episode_rows),
            default=0,
        ),
        "max_camera_source_time_skew_ns": max(
            (int(row.get("timing", {}).get("max_camera_source_time_skew_ns", 0)) for row in episode_rows),
            default=0,
        ),
        "max_stage2_entry_q5_target_step_rad": max(
            (
                float(row.get("control", {}).get("stage2_entry_q5_target_step_rad") or 0.0)
                for row in episode_rows
            ),
            default=0.0,
        ),
        "min_handle_angle_deg": min(
            (
                float(row.get("physical_result", {}).get("max_handle_angle_deg", 0.0))
                for row in episode_rows
            ),
            default=0.0,
        ),
        "min_door_gap_before_release_m": min(
            (
                float(row.get("physical_result", {}).get("max_door_gap_before_release_m", 0.0))
                for row in episode_rows
            ),
            default=0.0,
        ),
        "min_door_gap_at_stage2_end_m": min(
            (
                float(row.get("physical_result", {}).get("door_gap_at_stage2_end_m") or 0.0)
                for row in episode_rows
            ),
            default=0.0,
        ),
        "min_final_door_angle_deg": min(
            (
                float(row.get("physical_result", {}).get("final_door_angle_deg", 0.0))
                for row in episode_rows
            ),
            default=0.0,
        ),
        "nonzero_handle_unique_frame_pair_rows": sum(
            int(row.get("contacts", {}).get("nonzero_handle_unique_frame_pair_rows", 0))
            for row in episode_rows
        ),
        "max_penetration_m": max(
            (float(row.get("contacts", {}).get("max_penetration_m", 0.0)) for row in episode_rows),
            default=0.0,
        ),
    }
    if task_name != "auto_open":
        delivery_metrics = {
            name: delivery_metrics[name]
            for name in (
                "total_frames",
                "nominal_hz",
                "max_sim_tick_jitter_ns",
                "max_camera_source_time_skew_ns",
            )
        }
    machine_report = {
        "schema_version": SCHEMA_VERSION,
        **ee_metadata,
        "requested_seeds": [int(seed) for seed in seeds],
        "total_episodes": len(episode_rows),
        "accepted_episodes": accepted,
        "manual_aborted_episodes": sum(row.get('termination_reason') == 'manual_abort' for row in episode_rows),
        "completed_episodes": sum(row.get('termination_reason') != 'manual_abort' for row in episode_rows),
        "quarantined_episodes": len(episode_rows) - accepted,
        "collection_wall_time_s": int(collection_wall_time_s),
        "delivery_metrics": delivery_metrics,
        "stage_duration_s": stage_summary,
        "reason_distribution": reason_counts,
        "quarantine": quarantine,
        "exceptions": exceptions,
        "episodes": episode_rows,
    }
    _json_dump(root / "acceptance_report.json", machine_report)
    _json_dump(
        root / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "requested_seeds": [int(seed) for seed in seeds],
            **ee_metadata,
            "requested_episodes": len(seeds),
            "collection_wall_time_s": int(collection_wall_time_s),
            "camera_mount_randomization": {
                "position_radius_m": float(camera_mount_position_noise_m),
                "rotation_angle_deg": float(camera_mount_rotation_noise_deg),
                "focal_scale_fraction": float(camera_focal_scale_noise_fraction),
                "principal_point_radius_px": float(camera_principal_point_noise_px),
                "distortion_relative_fraction": float(camera_distortion_noise_fraction),
                "episode_constant": True,
                "independent_per_camera": True,
            },
            "acceptance_report": "acceptance_report.json",
            "human_report": "DATASET_ACCEPTANCE_SUMMARY_ZH.md",
            "shards": shard_rows,
        },
    )
    if task_name != "auto_open":
        rows = ["| Seed | 结果 | 帧数 | 原因 |", "|---:|---|---:|---|"]
        rows.extend(
            f"| {row['seed']} | {'通过' if row.get('accepted') else '隔离'} | "
            f"{row.get('frames', row.get('length', 0))} | "
            f"{'; '.join(row.get('reasons', [])) or '无'} |"
            for row in episode_rows
        )
        (root / "DATASET_ACCEPTANCE_SUMMARY_ZH.md").write_text(
            f"# {task_name} 标准数据整批验收摘要\n\n"
            f"EE记录模式：`{ee_metadata['ee_recording_mode']}`；局部X轴旋转：`{ee_metadata['ee_frame']['local_x_rotation_from_urdf_deg']} deg`。\n\n"
            f"通过：{accepted}/{len(seeds)}；墙钟耗时：{int(collection_wall_time_s)} s。\n\n"
            + "\n".join(rows)
            + "\n",
            encoding="utf-8",
        )
        return machine_report
    rows = [
        "| seed | 结果 | 帧数 | Stage2入口q5步进(rad) | 把手非零接触 | 终态稳定帧 | 原因 |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in episode_rows:
        rows.append(
            f"| {row['seed']} | {'通过' if row.get('accepted') else '隔离'} | "
            f"{row.get('frames', 0)} | "
            f"{float(row.get('control', {}).get('stage2_entry_q5_target_step_rad') or 0.0):.6f} | "
            f"{int(row.get('contacts', {}).get('nonzero_handle_unique_frame_pair_rows', 0))} | "
            f"{int(row.get('terminal_actual', {}).get('window_frames', 0))} | "
            f"{'; '.join(row.get('reasons', [])) or '无'} |"
        )
    dagger_rows = [row for row in episode_rows if "dagger_terminal" in row]
    dagger_note = ""
    if dagger_rows:
        diagnostic_counts = {}
        for row in dagger_rows:
            for reason in row.get("formal_expert_reference_reasons", []):
                diagnostic_counts[reason] = diagnostic_counts.get(reason, 0) + 1
        dagger_note = (
            "\nDAgger 样本按任务完成、控制来源对齐及共用数据格式检查验收。"
            "正式专家流程诊断单独保留：\n\n"
            f"`{json.dumps(diagnostic_counts, ensure_ascii=False)}`\n"
        )
    (root / "DATASET_ACCEPTANCE_SUMMARY_ZH.md").write_text(
        "# AutoOpen 标准数据整批验收摘要\n\n"
        f"- EE记录模式：`{ee_metadata['ee_recording_mode']}`；局部X轴旋转：`{ee_metadata['ee_frame']['local_x_rotation_from_urdf_deg']} deg`\n"
        f"- 标准版本：`{SCHEMA_VERSION}`\n"
        f"- 请求/完成 episode：`{len(seeds)}/{len(episode_rows)}`\n"
        f"- 通过：`{accepted}`\n"
        f"- 隔离：`{len(episode_rows) - accepted}`\n"
        f"- 整批墙钟耗时：`{int(collection_wall_time_s)} s`\n"
        f"- 总训练帧：`{total_frames}`；状态、动作及两路相机：`{CONTROL_HZ} Hz`\n"
        f"- 最大仿真时钟抖动：`{delivery_metrics['max_sim_tick_jitter_ns']} ns`；最大跨相机源状态时间偏差：`{delivery_metrics['max_camera_source_time_skew_ns']} ns`\n"
        f"- Stage2入口最大q5目标步进：`{delivery_metrics['max_stage2_entry_q5_target_step_rad']:.6f} rad`\n"
        f"- 把手最小最大按压角：`{delivery_metrics['min_handle_angle_deg']:.3f} deg`；释放前最小最大门缝：`{delivery_metrics['min_door_gap_before_release_m']:.4f} m`；Stage2结束最小门缝：`{delivery_metrics['min_door_gap_at_stage2_end_m']:.4f} m`；最小最终门角：`{delivery_metrics['min_final_door_angle_deg']:.3f} deg`\n"
        f"- 把手非零唯一帧/物体对记录总数：`{delivery_metrics['nonzero_handle_unique_frame_pair_rows']}`；最大穿透：`{delivery_metrics['max_penetration_m']:.6f} m`\n"
        f"- 三阶段时长统计：`{json.dumps(stage_summary, ensure_ascii=False)}`\n"
        f"- 隔离原因：`{json.dumps(reason_counts, ensure_ascii=False)}`\n"
        f"- 例外：`{json.dumps(exceptions, ensure_ascii=False)}`\n\n"
        "## Episode 明细\n\n" + "\n".join(rows) + "\n" + dagger_note,
        encoding="utf-8",
    )
    return machine_report
