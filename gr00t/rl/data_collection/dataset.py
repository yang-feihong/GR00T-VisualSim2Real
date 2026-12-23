"""Shared dataset projection and validation over the single episode contract."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from .episode import EpisodeData, EpisodeWriter
from .recording import _json_dump, _jsonl_write, _verify_video, _feature_stats
from .schema import (ACTION_NAMES, OBSERVATION_STATE_NAMES, CONTROL_HZ, SCHEMA_VERSION,
                     DEFAULT_EE_RECORDING_MODE, validate_ee_recording_mode, ee_recording_metadata,
                     camera_streams_for_mode)
from .ee_commands import LEGACY_ACTION_SEMANTICS_VERSION, action_semantics_metadata, action_audit_reasons
from gr00t.rl.simulator.isaacsim.asset_provenance import reference_asset_snapshots

def _camera_layout(camera_mode: str, task_kind="door"):
    streams = camera_streams_for_mode(camera_mode, task_kind=task_kind)
    keys = tuple(stream["key"] for stream in streams.values())
    shapes = {stream["key"]: tuple(stream["shape"]) for stream in streams.values()}
    transforms = {
        stream["key"]: {
            "source_camera_name": source_name,
            "source_shape_hwc": list(stream["source_shape"]),
            "dataset_shape_hwc": list(stream["shape"]),
            "operation": stream["transform"],
            "source_to_dataset_pixel_homography": [
                list(row) for row in stream["source_to_dataset_pixel_homography"]
            ],
        }
        for source_name, stream in streams.items()
    }
    return keys, shapes, transforms


from gr00t.rl.resource_trace import traced_call


class DatasetWriter:
    """The shared external save API; task acceptance is an injected pure policy."""

    def __init__(self, root: Path, *, camera_calibration=None, simulation_provenance=None,
                 acceptance=None):
        self.acceptance = acceptance
        self.root = Path(root)
        self.camera_calibration = dict(camera_calibration or {})
        self.simulation_provenance = dict(simulation_provenance or {})
        from .timing import TIMING_SEMANTICS
        self.simulation_provenance["timing_semantics"] = dict(TIMING_SEMANTICS)
        self.ee_recording_mode = validate_ee_recording_mode(
            self.simulation_provenance.get("ee_recording_mode", DEFAULT_EE_RECORDING_MODE)
        )
        self.ee_metadata = ee_recording_metadata(self.ee_recording_mode)
        self.ee_metadata.update(action_semantics_metadata(
            self.simulation_provenance.get("action_semantics_version", LEGACY_ACTION_SEMANTICS_VERSION)
        ))
        self.simulation_provenance.update(self.ee_metadata)
        renderer_config_id = self.simulation_provenance.get("camera_calibration_id")
        if renderer_config_id:
            self.camera_calibration["renderer_runtime_camera_config_id"] = str(renderer_config_id)
            self.simulation_provenance["renderer_runtime_camera_config_id"] = str(
                renderer_config_id
            )
        self.camera_mode = str(self.simulation_provenance.get("camera_mode", "dual"))
        self.camera_keys, self.camera_shapes, image_transforms = _camera_layout(self.camera_mode, self.simulation_provenance.get("task_type", "door"))
        self.camera_calibration["dataset_image_transforms"] = image_transforms
        calibration_payload = json.dumps(
            self.camera_calibration,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        calibration_id = hashlib.sha256(calibration_payload).hexdigest()
        self.camera_calibration["calibration_id"] = calibration_id
        self.camera_calibration["calibration_id_source"] = (
            "sha256_of_effective_renderer_config_and_dataset_pixel_transforms"
        )
        self.simulation_provenance["camera_calibration_id"] = calibration_id
        self.accepted = []
        self.quarantined = []
        self.boundaries = {}
        self._states = []
        self._actions = []
        self._global_frames = 0
        self._episode_reports = []

    def write_episode(self, episode: EpisodeData):
        self.simulation_provenance.setdefault("task_type", episode.task.get("kind", "unknown"))
        self.simulation_provenance.setdefault("task_description", episode.task.get("description", "Manipulate the target."))
        action_version = episode.provenance.get("action_semantics_version", LEGACY_ACTION_SEMANTICS_VERSION)
        if self._episode_reports and self.ee_metadata.get("action_semantics_version") != action_version:
            raise ValueError("mixed action_semantics_version in dataset writer")
        self.ee_metadata.update(action_semantics_metadata(action_version))
        self.simulation_provenance.update(action_semantics_metadata(action_version))
        mode = validate_ee_recording_mode(
            episode.provenance.get("ee_recording_mode", self.ee_recording_mode)
        )
        if mode != self.ee_recording_mode:
            raise ValueError("mixed ee_recording_mode in dataset writer")
        state = np.asarray(episode.observation_state, dtype=np.float32)
        action = np.asarray(episode.action, dtype=np.float32)
        reasons = list(episode.acceptance_reasons)
        if state.ndim != 2 or state.shape[1:] != (58,):
            reasons.append(f"observation_state_shape:{state.shape}")
        if action.ndim != 2 or action.shape[1:] != (25,):
            reasons.append(f"action_shape:{action.shape}")
        frames = len(state)
        if not frames and not reasons:
            reasons.append("empty_episode")
        if len(action) != frames:
            reasons.append("state_action_frame_count_mismatch")
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            reasons.append("non_finite_training_values")
        if frames and state.shape == (frames, 58) and action.shape == (frames, 25):
            audit_state_fields = (
                ("arm_joint_position", slice(0, 6)),
                ("arm_joint_velocity", slice(6, 12)),
                ("gripper_feedback", 12),
                ("b2_joint_position", slice(13, 25)),
                ("b2_joint_velocity", slice(25, 37)),
            )
            for name, state_index in audit_state_fields:
                if name not in episode.raw_audit:
                    continue
                expected = np.asarray(episode.raw_audit[name], dtype=np.float32)
                actual = state[:, state_index]
                if expected.shape != actual.shape or not np.allclose(
                    actual, expected, rtol=0.0, atol=1.0e-6
                ):
                    reasons.append(f"training_state_raw_audit_mismatch:{name}")
            audit_action_fields = (
                ("base_command_dispatched", slice(0, 3)),
                ("arm_teleop_inactive_dispatched", 3),
                ("arm_reset_dispatched", 4),
                ("gripper_target_dispatched", 14),
            )
            for name, action_index in audit_action_fields:
                if name not in episode.raw_audit:
                    continue
                expected = np.asarray(episode.raw_audit[name], dtype=np.float32)
                actual = action[:, action_index]
                if expected.shape != actual.shape or not np.allclose(
                    actual, expected, rtol=0.0, atol=1.0e-6
                ):
                    reasons.append(f"training_action_raw_audit_mismatch:{name}")
            reasons.extend(action_audit_reasons(action, episode.raw_audit, action_version, ee_recording_mode=self.ee_recording_mode))
        use_staged_videos = bool(episode.staged_videos)
        images_enabled = bool(episode.provenance.get("images_enabled", True))
        camera_mode = str(episode.provenance.get("camera_mode", self.camera_mode))
        camera_keys, camera_shapes, _ = _camera_layout(camera_mode, self.simulation_provenance.get("task_type", "door"))
        if camera_mode != self.camera_mode:
            reasons.append(f"camera_mode_mismatch:{camera_mode}:{self.camera_mode}")
        for key in camera_keys if images_enabled else ():
            if use_staged_videos:
                count = int(episode.image_frame_counts.get(key, -1))
                path = episode.staged_videos.get(key)
                if path is None or not Path(path).is_file():
                    reasons.append(f"missing_camera:{key}")
                elif count != frames:
                    reasons.append(f"camera_frame_count:{key}:{count}:{frames}")
                else:
                    try:
                        _verify_video(Path(path), camera_shapes[key], frames)
                    except (RuntimeError, ValueError) as exc:
                        reasons.append(f"camera_video_invalid:{key}:{exc}")
            elif key not in episode.images:
                reasons.append(f"missing_camera:{key}")
            elif len(episode.images[key]) != frames:
                reasons.append(f"camera_frame_count:{key}:{len(episode.images[key])}:{frames}")

        episode.provenance = {**self.simulation_provenance, **episode.provenance,
                              "camera_calibration": self.camera_calibration}
        boundary = None
        metrics = {}
        if self.acceptance is not None:
            policy_reasons, boundary, metrics = self.acceptance(
                episode, ee_recording_mode=self.ee_recording_mode)
            reasons.extend(policy_reasons)
        reasons = sorted(set(reasons))
        stages = np.asarray(episode.raw_audit.get("task_stage", episode.raw_audit.get("autoopen_stage", ())))
        episode_report = {
            "episode_index": episode.episode_index, "seed": episode.seed,
            "frames": frames, "accepted": not reasons, "reasons": reasons,
            "execution_status": episode.outcome.get('execution_status', 'finished'),
            "termination_reason": episode.outcome.get('termination_reason'),
            "stage_duration_s": {str(stage): float(np.count_nonzero(stages == stage) / CONTROL_HZ)
                                 for stage in np.unique(stages)},
            "diagnostics": metrics,
        }
        episode.diagnostics = {**episode.diagnostics, "acceptance_metrics": metrics}
        episode_report.update(self.ee_metadata)
        self._episode_reports.append(episode_report)
        audit = dict(episode.raw_audit)
        if boundary is not None:
            audit["physical_phase"] = np.asarray(boundary.physical_phase)
        episode.raw_audit = audit
        EpisodeWriter(self.root).write(
            episode, reasons=reasons, global_start=self._global_frames,
            camera_shapes=camera_shapes if images_enabled else {},
        )
        if reasons:
            self.quarantined.append(
                {
                    "episode_index": episode.episode_index,
                    "seed": episode.seed,
                    "frames": frames,
                    "reasons": reasons,
                    "provenance": dict(episode.provenance),
                }
            )
            return False

        self.accepted.append(
            {
                "episode_index": episode.episode_index,
                "seed": episode.seed,
                "length": frames,
                "events": dict(episode.event_frames),
                "provenance": dict(episode.provenance),
            }
        )
        self.boundaries[str(episode.episode_index)] = {
            name: {
                "start_frame": item.start_frame,
                "stop_frame": item.stop_frame,
                "start_time_s": item.start_frame / CONTROL_HZ,
                "stop_time_s": item.stop_frame / CONTROL_HZ,
                "trigger": item.trigger,
            }
            for name, item in (boundary.boundaries.items() if boundary is not None else ())
        }
        self._states.append(state)
        self._actions.append(action)
        self._global_frames += frames
        return True

    @traced_call("recording.finalize_dataset")
    def finalize(self):
        meta = self.root / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        _jsonl_write(meta / "tasks.jsonl", [{"task_index": 0, "task": self.simulation_provenance.get("task_description", "Manipulate the target.")}])
        _jsonl_write(meta / "episodes.jsonl", self.accepted)
        _json_dump(meta / "stage_boundaries.json", self.boundaries)
        provenance = {
            "schema_version": SCHEMA_VERSION,
            **self.simulation_provenance,
            "episodes": {
                str(item["episode_index"]): item.get("provenance", {})
                for item in (*self.accepted, *self.quarantined)
            },
        }
        from .provenance import ProvenanceStore
        _json_dump(meta / "simulation_provenance.json", ProvenanceStore(self.root).pack(provenance))
        _json_dump(meta / "camera_calibration.json", self.camera_calibration)
        _json_dump(
            meta / "acceptance_report.json",
            {
                "schema_version": SCHEMA_VERSION,
                "camera_calibration_id": self.camera_calibration.get("calibration_id"),
                **self.ee_metadata,
                "total_episodes": len(self.accepted) + len(self.quarantined),
                "accepted_episodes": len(self.accepted),
                "manual_aborted_episodes": sum(row.get('termination_reason') == 'manual_abort' for row in self._episode_reports),
                "completed_episodes": sum(row.get('termination_reason') != 'manual_abort' for row in self._episode_reports),
                "quarantined_episodes": len(self.quarantined),
                "quarantine": [reference_asset_snapshots(
                    row, path="meta/simulation_provenance.json",
                    pointer_prefix=f"/episodes/{row['episode_index']}")
                    for row in self.quarantined],
                "exceptions": [],
                "episodes": self._episode_reports,
            },
        )
        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": [58],
                "names": list(OBSERVATION_STATE_NAMES),
            },
            "action": {
                "dtype": "float32",
                "shape": [25],
                "names": list(ACTION_NAMES),
            },
        }
        if self.camera_mode != "none":
            features.update(
                {
                    key: {"dtype": "video", "shape": list(shape)}
                    for key, shape in self.camera_shapes.items()
                }
            )
        _json_dump(
            meta / "info.json",
            {
                "codebase_version": "v2.0",
                "schema_version": SCHEMA_VERSION,
                **self.ee_metadata,
                "camera_calibration_id": self.camera_calibration.get("calibration_id"),
                "task_type": self.simulation_provenance.get("task_type", "unknown"),
                "physics_started": self.simulation_provenance.get("physics_started", True),
                "fps": CONTROL_HZ,
                "total_episodes": len(self.accepted),
                "total_frames": self._global_frames,
                "total_tasks": 1,
                "chunks_size": 1000,
                "features": features,
                "splits": {"train": f"0:{len(self.accepted)}"},
            },
        )
        stats = {}
        if self._states:
            stats["observation.state"] = _feature_stats(np.concatenate(self._states))
            stats["action"] = _feature_stats(np.concatenate(self._actions))
        _json_dump(meta / "stats.json", stats)
        rows = ["| seed | 结果 | 帧数 | 原因 |", "|---:|---|---:|---|"]
        for report in self._episode_reports:
            rows.append(f"| {report['seed']} | {'通过' if report['accepted'] else '隔离'} | "
                        f"{report['frames']} | {'; '.join(report['reasons']) or '无'} |")
        (self.root / "DATASET_ACCEPTANCE_SUMMARY_ZH.md").write_text(
            f"# 实验数据验收摘要\n\nEE记录模式：`{self.ee_recording_mode}`\n\n" + "\n".join(rows) + "\n", encoding="utf-8")
        return self.report

    @property
    def report(self):
        return {"schema_version": SCHEMA_VERSION, **self.ee_metadata,
                "manual_aborted_episodes": sum(row.get('termination_reason') == 'manual_abort' for row in self._episode_reports),
                "completed_episodes": sum(row.get('termination_reason') != 'manual_abort' for row in self._episode_reports),
                "total_episodes": len(self.accepted) + len(self.quarantined),
                "accepted_episodes": len(self.accepted), "quarantined_episodes": len(self.quarantined),
                "quarantine": self.quarantined, "episodes": self._episode_reports, "exceptions": []}

