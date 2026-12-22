"""Task-independent episode contract and the sole episode payload writer.

Task code computes acceptance and supplies measurements; it never defines a
second disk schema. LeRobot batch indexes are projections of this contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
import json
import os
import shutil
import uuid

import numpy as np

from .recording import (
    _write_raw_audit, _write_raw_contacts, _write_training_parquet,
    _encode_and_verify_video,
)
from .schema import CONTROL_HZ, EPISODE_SCHEMA_VERSION
from .timing import TIMING_SEMANTICS
from gr00t.rl.resource_trace import traced_call



def json_value(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return {"nonfinite": str(value)}
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


@dataclass
class EpisodeData:
    episode_index: int
    seed: int
    observation_state: np.ndarray = field(default_factory=lambda: np.empty((0, 58), np.float32))
    action: np.ndarray = field(default_factory=lambda: np.empty((0, 25), np.float32))
    images: Mapping[str, Sequence[np.ndarray]] = field(default_factory=dict)
    raw_audit: Mapping[str, Any] = field(default_factory=lambda: {
        "frame_index": np.empty(0, np.int64), "sim_time_ns": np.empty(0, np.int64),
        "task_stage": np.empty(0, dtype=str)})
    staged_videos: Mapping[str, Path] = field(default_factory=dict)
    image_frame_counts: Mapping[str, int] = field(default_factory=dict)
    raw_contacts: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    event_frames: Mapping[str, int | None] = field(default_factory=dict)
    acceptance_reasons: Sequence[str] = field(default_factory=tuple)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    camera_timing: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    task: Mapping[str, Any] = field(default_factory=dict)
    outcome: Mapping[str, Any] = field(default_factory=dict)
    planning: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    availability: Mapping[str, str] = field(default_factory=dict)
    instance_segmentation: Mapping[str, Path] = field(default_factory=dict)


def normalize_audit(audit):
    """Legacy collector aliases terminate here; all newly written core names agree."""
    result = dict(audit)
    for old, new in (("autoopen_stage", "task_stage"),
                     ("gripper_ee_pose_world_xyzw", "ee_pose_world_xyzw"),
                     ("post_gripper_ee_pose_world_xyzw", "post_ee_pose_world_xyzw")):
        if old in result:
            result.setdefault(new, result.pop(old))
    return result


class EpisodeWriter:
    """Single disk API for every task, stage, successful or rejected episode.

    Publish manifest last. No manifest marked complete exists after a failed write.
    Frame intervals are half-open; all trace arrays live in one pickle-free NPZ.
    """

    def __init__(self, root):
        self.root = Path(root)

    def attach_replay_cameras(self, *, videos, camera_shapes, camera_timing,
                              provenance, episode_index=0, instance_segmentation=None):
        """Register validated replay outputs without rewriting canonical traces."""
        reader = EpisodeReader(self.root, episode_index)
        manifest = dict(reader.manifest)
        if not manifest['acceptance']['accepted']:
            raise ValueError('camera replay requires an accepted canonical episode')
        if set(videos) != set(camera_shapes) or not videos:
            raise ValueError('replay videos must cover every configured camera')
        registered = {}
        for key, name in videos.items():
            path = (self.root / name).resolve()
            relative = path.relative_to(self.root.resolve())
            from .recording import _verify_video
            _verify_video(path, camera_shapes[key], manifest['frames'])
            registered[key] = str(relative)
        # Publish the updated manifest only after all videos and timing validate.
        for key in videos:
            rows = [row for row in camera_timing if row.get('camera') == key]
            if len(rows) != manifest['frames']:
                raise ValueError(f'replay camera timing count differs from frames: {key}')
            if [int(row['frame_index']) for row in rows] != list(range(manifest['frames'])):
                raise ValueError(f'replay camera timing indices are not aligned: {key}')
        timing_path = reader.directory / 'camera_timing.json'
        atomic_json(timing_path, camera_timing)
        manifest['files'] = {**manifest['files'], 'camera_timing': str(timing_path.relative_to(self.root))}
        manifest['videos'] = registered
        from .instance_segmentation import publish_instance_streams
        source_times = [row['source_sim_time_ns'] for row in camera_timing
                        if row.get('camera') == next(iter(videos)) and 'source_sim_time_ns' in row]
        manifest['instance_segmentation'] = publish_instance_streams(self.root,
            instance_segmentation or {}, camera_shapes, manifest['frames'],
            reader.directory/'instance_segmentation',
            sim_time_ns=source_times if len(source_times) == manifest['frames'] else None)
        manifest.setdefault('availability', {})['instance_segmentation'] = (
            'recorded' if manifest['instance_segmentation'] else 'not_recorded')
        from .provenance import ProvenanceStore
        manifest['provenance'] = ProvenanceStore(self.root).pack({
            **manifest['provenance'], **provenance, 'images_enabled': True,
        })
        atomic_json(reader.directory / 'manifest.json', manifest)
        return reader.directory / 'manifest.json'

    @traced_call("recording.write_episode")
    def write(self, episode: EpisodeData, *, reasons=None, global_start=0,
              camera_shapes=None):
        from .provenance import ProvenanceStore
        episode.provenance = ProvenanceStore(self.root).pack(episode.provenance)
        reasons = sorted(set(episode.acceptance_reasons if reasons is None else reasons))
        state = np.asarray(episode.observation_state, dtype=np.float32)
        action = np.asarray(episode.action, dtype=np.float32)
        frames = len(state)
        if state.shape != (frames, 58) or action.shape != (frames, 25):
            raise ValueError("episode requires aligned [N,58] states and [N,25] actions")
        audit = normalize_audit(episode.raw_audit)
        if frames and not {"frame_index", "sim_time_ns", "task_stage"} <= audit.keys():
            raise ValueError("nonempty episodes require frame_index, sim_time_ns and task_stage")
        if frames and (np.any(np.diff(audit["sim_time_ns"]) <= 0)
                       or not np.array_equal(audit["frame_index"], np.arange(frames))):
            raise ValueError("episode frame indices or simulation times are not monotonic")
        for name, values in audit.items():
            if len(values) != frames:
                raise ValueError(f"episode channel {name} length differs from frames")
        for contact in episode.raw_contacts:
            if not 0 <= int(contact["frame_index"]) < frames:
                raise ValueError("contact references an unknown frame")
        chunk = f"chunk-{episode.episode_index // 1000:03d}"
        name = f"episode_{episode.episode_index:06d}"
        directory = self.root / "episodes" / name
        manifest_path = directory / "manifest.json"
        existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        episode_id = existing.get("episode_id", uuid.uuid4().hex)
        # Invalidate a previous publication before mutating any of its files.
        atomic_json(manifest_path, {"schema_version": EPISODE_SCHEMA_VERSION,
                                   "episode_id": episode_id, "status": "writing"})
        raw_root = self.root if not reasons else self.root / "quarantine"
        files = {}

        def relative(path):
            return str(path.relative_to(self.root))

        for key, folder, writer, values in (
            ("states", "raw_audit", _write_raw_audit, audit),
            ("contacts", "raw_contacts", _write_raw_contacts, episode.raw_contacts),
        ):
            path = raw_root / folder / chunk / (name + ".parquet")
            if key == "states":
                writer(path, values, frames)
            else:
                writer(path, values)
            files[key] = relative(path)
        execution_path = directory / "execution.npz"
        np.savez_compressed(execution_path, observation_state=state, action=action)
        files["execution"] = relative(execution_path)
        if not reasons and frames:
            path = self.root / "data" / chunk / (name + ".parquet")
            _write_training_parquet(path, episode.episode_index, state, action, global_start)
            files["training"] = relative(path)
        else:
            # Re-exporting a rejected episode must not leave accepted training data.
            (self.root / "data" / chunk / (name + ".parquet")).unlink(missing_ok=True)
        videos = {}
        for key, shape in (camera_shapes or {}).items():
            source = episode.staged_videos.get(key)
            images = episode.images.get(key)
            if source is None and images is None:
                continue
            destination = raw_root / "videos" / key / chunk / (name + ".mp4")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source is not None:
                if not Path(source).is_file():
                    continue
                if Path(source).resolve() != destination.resolve():
                    shutil.move(str(source), destination)
            else:
                _encode_and_verify_video(destination, images, shape)
            videos[key] = relative(destination)
        from .instance_segmentation import publish_instance_streams
        instance_segmentation = publish_instance_streams(self.root,
            episode.instance_segmentation, camera_shapes or {}, frames,
            raw_root/'instance_segmentation'/chunk/name, sim_time_ns=audit.get('sim_time_ns'))
        if episode.camera_timing:
            path = directory / "camera_timing.json"
            atomic_json(path, episode.camera_timing)
            files["camera_timing"] = relative(path)
        arrays = {}

        def pack(value):
            if hasattr(value, "detach"):
                value = value.detach().cpu().numpy()
            if isinstance(value, np.ndarray):
                if value.dtype.kind == "O":
                    raise ValueError("object arrays are forbidden in episode artifacts")
                key = f"array_{len(arrays):06d}"
                arrays[key] = value
                return {"array": key, "dtype": str(value.dtype), "shape": list(value.shape)}
            if isinstance(value, Mapping):
                return {str(k): pack(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return [pack(v) for v in value]
            return json_value(value)

        planning = pack(episode.planning)
        diagnostics = pack(episode.diagnostics)
        artifacts = directory / "arrays.npz"
        np.savez_compressed(artifacts, **arrays)
        files["arrays"] = relative(artifacts)
        stages = np.asarray(audit.get("task_stage", ())).astype(str)
        times = np.asarray(audit.get("sim_time_ns", ()), dtype=np.int64)
        stage_instances, events = [], []
        start = 0
        for stop in range(1, frames + 1):
            if stop == frames or stages[stop] != stages[start]:
                instance = {"id": f"stage_{len(stage_instances):04d}", "name": stages[start],
                            "start_frame": start, "stop_frame": stop,
                            "start_sim_time_ns": int(times[start]),
                            "stop_sim_time_ns": int(times[stop]) if stop < frames else int(times[-1] + 1e9 / CONTROL_HZ)}
                stage_instances.append(instance)
                events.append({"kind": "stage_enter", "frame_index": start,
                               "sim_time_ns": int(times[start]), "stage_instance_id": instance["id"]})
                start = stop
        for plan in planning:
            frame = plan.get("frame_index")
            plan["stage_instance_id"] = next((s["id"] for s in stage_instances
                if frame is not None and s["start_frame"] <= frame < s["stop_frame"]), None)
            events.append({"kind": "planning", "frame_index": frame,
                           "sim_time_ns": plan.get("sim_time_ns"),
                           "plan_id": plan["id"], "stage_instance_id": plan["stage_instance_id"]})
        for key, frame in episode.event_frames.items():
            events.append({"kind": key, "frame_index": frame})
        atomic_json(directory / "planning.json", planning)
        atomic_json(directory / "events.json", events)
        atomic_json(directory / "diagnostics.json", diagnostics)
        for key in ("planning", "events", "diagnostics"):
            files[key] = relative(directory / (key + ".json"))
        atomic_json(manifest_path, {
            "schema_version": EPISODE_SCHEMA_VERSION, "episode_id": episode_id,
            "episode_index": episode.episode_index, "seed": int(episode.seed),
            "status": "complete", "frames": frames, "control_hz": CONTROL_HZ,
            "task": {"kind": "unknown", "variant": None, "operation": None, "description": None, **episode.task},
            "outcome": {"execution_status": "finished", "task_success": None, "terminal_success": None,
                        "requested_terminal_stage": None, "failure_reason": None, "failure_stage": None,
                        **episode.outcome},
            "acceptance": {"accepted": not reasons, "reasons": reasons},
            "conventions": {"length": "m", "angle": "rad", "time": "ns",
                            "world": "simulation_world_z_up", "quaternion": "xyzw",
                            "root_state_quaternion": "wxyz", "interval": "[start,stop)"},
            "timing": TIMING_SEMANTICS, "stage_instances": stage_instances,
            "files": files, "videos": videos, "provenance": episode.provenance,
            "instance_segmentation": instance_segmentation,
            "availability": {"planning": "recorded" if planning else "not_recorded",
                             "instance_segmentation": "recorded" if instance_segmentation else "not_recorded",
                             "states": "recorded" if frames else "not_recorded",
                             "contacts": "recorded" if episode.raw_contacts or episode.provenance.get("contact_audit") else "not_recorded",
                             "post_state": "recorded" if "post_root_state" in audit else "not_recorded",
                             **episode.availability},
        })
        return manifest_path


class EpisodeReader:
    """Shared read API for the canonical episode (no task-name dispatch)."""

    def __init__(self, root, episode_index=0):
        self.root = Path(root)
        self.directory = self.root / "episodes" / f"episode_{episode_index:06d}"
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest.get("schema_version") != EPISODE_SCHEMA_VERSION:
            raise ValueError("unsupported episode schema")
        if self.manifest.get("status") != "complete":
            raise ValueError("episode is not completely published")

    def provenance(self):
        from .provenance import resolve_provenance
        return resolve_provenance(self.root, self.manifest['provenance'])

    def table(self, kind):
        import pyarrow.parquet as pq
        table = pq.read_table(self.root / self.manifest["files"][kind])
        shapes = json.loads((table.schema.metadata or {}).get(b"tensor_shapes", b"{}"))
        result = {}
        for key in table.column_names:
            field_type = table.schema.field(key).type
            scalar_type = field_type.value_type if hasattr(field_type, "value_type") else field_type
            values = np.asarray(table[key].to_pylist(), dtype=scalar_type.to_pandas_dtype())
            if key in shapes:
                values = values.reshape(len(values), *shapes[key])
            result[key] = values
        return result

    def records(self, kind):
        path = self.root / self.manifest["files"][kind]
        arrays = np.load(self.root / self.manifest["files"]["arrays"], allow_pickle=False)
        def unpack(value):
            if isinstance(value, dict) and set(value) == {"array", "dtype", "shape"}:
                return arrays[value["array"]]
            if isinstance(value, dict):
                return {k: unpack(v) for k, v in value.items()}
            if isinstance(value, list):
                return [unpack(v) for v in value]
            return value
        with arrays:
            return unpack(json.loads(path.read_text()))

    def execution(self):
        with np.load(self.root / self.manifest["files"]["execution"], allow_pickle=False) as values:
            return {key: values[key] for key in values.files}

    def instance_frame(self, camera_key, frame_index):
        """Return lossless IDs, validity mask, and that frame's native ID mapping."""
        from .instance_segmentation import read_instance_frame
        index = self.manifest.get('instance_segmentation', {})[camera_key]
        return read_instance_frame(self.root/index, frame_index)
