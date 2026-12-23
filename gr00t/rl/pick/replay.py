"""Restore batched canonical pick states for camera-only official collection."""

from gr00t.rl.pick.dataset import scene_descriptor_path

from gr00t.rl.pick.dataset import load_control_record
from gr00t.rl.data_collection.replay import render_frame_batches
from gr00t.rl.data_collection.replay_alignment import (
    ALIGNMENT_VERSION, replay_scene_translation, translate_replay_positions, verify_scene_position,
)

import json
import shutil

import torch

from gr00t.rl.data_collection.schema import (
    camera_streams_for_mode,
    ee_recording_metadata,
    read_ee_recording_mode,
    transform_collection_images,
)
from gr00t.rl.data_collection.recording import StreamingVideoEncoder, _json_dump, file_sha256
from gr00t.rl.pick.dataset import episode_dataset_root
from gr00t.rl.pick.official import validate_canonical_source


def completed_render_frames(lengths, pool_size, output_dir):
    """Report a frame only after its render/readback/encode body has returned."""
    from gr00t.rl.data_collection.progress import CompletedProgress

    progress = CompletedProgress(output_dir)
    completed_step = 0
    for frame, rows in render_frame_batches(lengths, pool_size):
        from gr00t.rl.data_collection.cancellation import get_stop_request
        get_stop_request().raise_if_requested()
        yield frame, rows
        cohort = rows[0] // pool_size
        length = max(lengths[cohort * pool_size : (cohort + 1) * pool_size])
        progress.completed(completed_step,
            f"stage=CAMERA_REPLAY cohort={cohort + 1}/{(len(lengths) + pool_size - 1) // pool_size} "
            f"frame={frame}/{length}\n", force=frame == length - 1)
        completed_step += 1


def replay_frame_batch(
    records, lengths, frame, episodes, distractor_template, scene_translation=None
):
    """Discard source-rank padding and use this rank's inert padding states."""
    pre = {}
    for key in records[0]["pre"]:
        if key == "distractor_states":
            states = distractor_template.clone()
            for row, (record, length, episode) in enumerate(zip(records, lengths, episodes)):
                count = len(episode.get("distractors", []))
                source = record["pre"][key][min(frame, length - 1)]
                if count > len(source) or count > states.shape[1]:
                    raise ValueError("Canonical distractor state count differs from its descriptor")
                states[row, :count] = source[:count]
                if scene_translation is not None:
                    states[row, :count, :3] = translate_replay_positions(
                        states[row, :count, :3], scene_translation[row]
                    )
            pre[key] = states[None]
        else:
            pre[key] = torch.stack(
                [
                    record["pre"][key][min(frame, length - 1)]
                    for record, length in zip(records, lengths)
                ]
            )[None]
            if scene_translation is not None and key in ("root_states", "object_state"):
                pre[key][0, :, :3] = translate_replay_positions(
                    pre[key][0, :, :3], scene_translation
                )
    return pre


def restore_frame(env, pre, index):
    """Restore all supplied rows together, without a simulator or policy step."""

    def at(key):
        return pre[key][index] if pre["root_states"].ndim == 3 else pre[key][index : index + 1]

    from gr00t.rl.data_collection.replay import restore_robot_state, refresh_restored_scene

    restore_robot_state(env.robot, at("dof_pos"), at("dof_vel"), root_state=at("root_states"))
    if getattr(env, "robot_basket", None) is not None:
        env.robot_basket.write_root_state_to_sim(at("root_states"))
    env.pick_object.write_root_state_to_sim(at("object_state"))
    for slot, obj in enumerate(env.pick_distractors):
        obj.write_root_state_to_sim(at("distractor_states")[:, slot])
    refresh_restored_scene(env, [env.pick_object, *env.pick_distractors])


def state_restore_validation(env, pre, index):
    """Check positions at buffer precision; keep other state limits absolute."""
    def at(key):
        return pre[key][index] if pre["root_states"].ndim == 3 else pre[key][index : index + 1]

    def compare(actual, expected, rigid=False):
        limit = torch.full_like(actual, 1e-5)
        if rigid:
            expected = expected.clone()
            flip = (actual[:, 3:7] * expected[:, 3:7]).sum(-1) < 0
            expected[:, 3:7] = torch.where(flip[:, None], -expected[:, 3:7], expected[:, 3:7])
            # PhysX actor/COM conversion can round a world position to an
            # adjacent float32 value. At x=634m that interval is already61um.
            position = expected[:, :3].to(actual.dtype)
            up = (torch.nextafter(position, torch.full_like(position, float("inf"))) - position).abs()
            down = (torch.nextafter(position, torch.full_like(position, -float("inf"))) - position).abs()
            spacing = torch.maximum(up, down).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
            limit[:, :3] = torch.maximum(limit[:, :3], spacing)
        difference = (actual - expected).abs().nan_to_num(nan=float("inf"), posinf=float("inf"))
        return torch.stack((difference.max(), (difference - limit).clamp_min(0).max()))

    errors = [
        compare(env.robot.data.root_state_w, at("root_states"), True),
        compare(env.pick_object.data.root_state_w, at("object_state"), True),
        compare(env.robot.data.joint_pos, at("dof_pos")),
        compare(env.robot.data.joint_vel, at("dof_vel")),
    ]
    for slot, obj in enumerate(env.pick_distractors):
        errors.append(compare(obj.data.root_state_w, at("distractor_states")[:, slot], True))
    absolute, excess = torch.stack(errors).amax(dim=0).tolist()
    return dict(absolute_error=absolute, excess_error=excess, valid=excess == 0.0)


def verify_replayed_scene(env, record, frame, row, source_origin, replay_origin, distractor_count):
    """Compare SDK positions to untouched source states in the shared room frame."""
    pre = record["pre"]
    def check(actual, recorded):
        return verify_scene_position(actual.detach().cpu().numpy(),
                                     recorded.detach().cpu().numpy(), source_origin, replay_origin)
    errors = [check(env.robot.data.root_state_w[row, :3], pre["root_states"][frame, :3]),
              check(env.pick_object.data.root_state_w[row, :3], pre["object_state"][frame, :3])]
    gripper = list(env.robot.body_names).index("gripper_link")
    errors.append(check(env.robot.data.body_pos_w[row, gripper], pre["ee_pos"][frame]))
    if getattr(env, "robot_basket", None) is not None:
        errors.append(check(env.robot_basket.data.root_state_w[row, :3], pre["root_states"][frame, :3]))
    for slot, actor in enumerate(env.pick_distractors[:distractor_count]):
        errors.append(check(actor.data.root_state_w[row, :3], pre["distractor_states"][frame, slot, :3]))
    return max(errors)


def render_shared_rank(args, runner, episodes):
    env, manager = runner.env, runner.rgb_camera_manager
    sources, fingerprints, records, lengths, source_origins = [], [], [], [], []
    for episode in episodes:
        seed = episode["seed"]
        matches = list(args.replay_source_dataset_dir.glob(f"logs/rank*-control/seed_{seed}"))
        if len(matches) != 1:
            raise ValueError(f"Canonical scene is not unique for seed {seed}")
        source = matches[0]
        sources.append(source)
        descriptor = json.loads(scene_descriptor_path(source).read_text())
        source_origins.append(descriptor["batch_scene_origin_m"])
        fingerprints.append(validate_canonical_source(source))
        record = load_control_record(source, map_location=env.device)
        records.append(record)
        lengths.append(len(record["observation_state"]))
    layout = camera_streams_for_mode("dual")
    encoders = [
        {
            stream["key"]: StreamingVideoEncoder(
                args.output_dir / f"seed_{episode['seed']}/.video_staging/{name}.mp4",
                stream["shape"],
            )
            for name, stream in layout.items()
        }
        for episode in episodes
    ]
    maximum_error = 0.0
    capture_timings = [[] for _ in episodes]
    from gr00t.rl.data_collection.instance_segmentation import InstanceSegmentationRecorder
    instance_recorders = [InstanceSegmentationRecorder(
        args.output_dir/f"seed_{episode['seed']}/.instance_staging", layout,
        enabled=bool(getattr(env.cfg, 'rgb_camera_instance_ids', False))) for episode in episodes]
    distractor_template = env.get_control_state()["distractor_states"].clone()
    replay_origins = env.scene.env_origins.detach().cpu().double().numpy()
    translation = torch.as_tensor([
        replay_scene_translation({"batch_scene_origin_m": source}, target)
        for source, target in zip(source_origins, replay_origins)
    ], device=env.device, dtype=torch.float64)
    alignments = [dict(version=ALIGNMENT_VERSION, frames_verified=0,
                       source_scene_origin_m=source, replay_scene_origin_m=target.tolist(),
                       translation_m=delta.tolist(), max_scene_error_m=0.)
                  for source, target, delta in zip(source_origins, replay_origins,
                                                  translation.detach().cpu().numpy())]
    try:
        pool_size = min(int(args.replay_render_batch_size), len(episodes))
        for frame, active_rows in completed_render_frames(lengths, pool_size, args.output_dir):
            pre = replay_frame_batch(
                records, lengths, frame, episodes, distractor_template, translation
            )
            restore_frame(env, pre, 0)
            cohort = active_rows[0] // pool_size
            cohort_length = max(lengths[cohort * pool_size : (cohort + 1) * pool_size])
            if frame % 50 == 0 or frame == cohort_length - 1:
                validation = state_restore_validation(env, pre, 0)
                error = validation["absolute_error"]
                maximum_error = max(maximum_error, error)
                if not validation["valid"]:
                    raise RuntimeError(
                        f"Canonical replay state mismatch: frame={frame} error={error} "
                        f"excess={validation['excess_error']}"
                    )
            for row in active_rows:
                error = verify_replayed_scene(env, records[row], min(frame, lengths[row] - 1),
                                              row, source_origins[row], replay_origins[row],
                                              len(episodes[row].get("distractors", [])))
                alignments[row]["frames_verified"] += 1
                alignments[row]["max_scene_error_m"] = max(alignments[row]["max_scene_error_m"], error)
            frames = manager.render_images_batch(active_rows, rig_names=list(layout))
            for row in active_rows:
                rendered = frames[row]
                instance_recorders[row].append(rendered, frame,
                    round(float(records[row]['sim_times'][frame])*1e9))
                from gr00t.rl.data_collection.timing import camera_frame_timing
                capture_timings[row].extend(camera_frame_timing(
                    manager, row, frame, round(float(records[row]["sim_times"][frame]) * 1e9), layout,
                ))
                images = transform_collection_images(
                    {name: rendered[name][0] for name in layout}, "dual"
                )
                for key, image in images.items():
                    encoders[row][key].append(image)
                if frame == lengths[row] - 1:
                    for encoder in encoders[row].values():
                        encoder.close()
        for group in encoders:
            for encoder in group.values():
                encoder.close()
        from gr00t.rl.data_collection.cancellation import get_stop_request
        get_stop_request().raise_if_requested()
        for row, (episode, source) in enumerate(zip(episodes, sources)):
            seed = episode["seed"]
            if validate_canonical_source(source) != fingerprints[row]:
                raise RuntimeError("Canonical source changed during camera replay")
            source_dataset = episode_dataset_root(source)
            shard = args.dataset_dir / f"episode-seed{seed}"
            shutil.copytree(source_dataset, shard)
            from gr00t.rl.data_collection.provenance import copy_provenance_files
            from gr00t.rl.data_collection.episode import EpisodeReader
            copy_provenance_files(source_dataset, shard,
                                  EpisodeReader(source_dataset).manifest['provenance'])
            from gr00t.rl.data_collection.recording import _jsonl_write
            from gr00t.rl.data_collection.timing import TIMING_SEMANTICS
            _jsonl_write(shard / "camera_timing/chunk-000/episode_000000.jsonl", capture_timings[row])
            info = json.loads((shard / "meta/info.json").read_text())
            for stream in layout.values():
                key = stream["key"]
                destination = shard / "videos" / key / "chunk-000/episode_000000.mp4"
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(encoders[row][key].path, destination)
                info["features"][key] = {"dtype": "video", "shape": list(stream["shape"])}
            provenance = json.loads((shard / "meta/simulation_provenance.json").read_text())
            frame_metadata = ee_recording_metadata(read_ee_recording_mode(provenance))
            info.update(frame_metadata)
            _json_dump(shard / "meta/info.json", info)
            provenance.update(frame_metadata)
            report_path = shard / "meta/acceptance_report.json"
            source_report = json.loads(report_path.read_text())
            source_report.update(frame_metadata)
            _json_dump(report_path, source_report)
            provenance.update(
                mode="official",
                timing_semantics=dict(TIMING_SEMANTICS),
                camera_mode="dual",
                images_enabled=True,
                physics_steps_during_replay=0,
                canonical_sha256=fingerprints[row],
                alignment_version=ALIGNMENT_VERSION,
                alignment_validation=alignments[row],
            )
            # Use the same calibration/pixel-transform contract as ordinary
            # shared dataset exports, while retaining canonical table bytes.
            from gr00t.rl.data_collection.dataset import DatasetWriter
            camera_provenance = dict(provenance)
            camera_provenance.pop('camera_calibration_id', None)
            projection = DatasetWriter(
                shard, camera_calibration=args.camera_mount_randomizations[seed],
                simulation_provenance=camera_provenance,
            )
            calibration = projection.camera_calibration
            provenance['camera_calibration_id'] = calibration['calibration_id']
            info['camera_calibration_id'] = calibration['calibration_id']
            source_report['camera_calibration_id'] = calibration['calibration_id']
            _json_dump(shard / 'meta/info.json', info)
            _json_dump(report_path, source_report)
            _json_dump(shard / "meta/simulation_provenance.json", provenance)
            _json_dump(
                shard / "meta/camera_calibration.json", calibration
            )
            from gr00t.rl.data_collection.episode import EpisodeWriter
            EpisodeWriter(shard).attach_replay_cameras(
                videos={stream['key']: f"videos/{stream['key']}/chunk-000/episode_000000.mp4"
                        for stream in layout.values()},
                camera_shapes={stream['key']: tuple(stream['shape']) for stream in layout.values()},
                camera_timing=capture_timings[row],
                instance_segmentation=instance_recorders[row].finish(),
                provenance={**provenance, 'camera_calibration': calibration},
            )
            for relative in ("data", "raw_audit", "raw_contacts"):
                file = f"{relative}/chunk-000/episode_000000.parquet"
                if file_sha256(shard / file) != file_sha256(source_dataset / file):
                    raise RuntimeError(f"Camera replay changed canonical table: {file}")
            _json_dump(
                args.output_dir / f"seed_{seed}/summary.json",
                {
                    "seed": seed,
                    "success": True,
                    "mode": "camera_replay",
                    "physics_steps": 0,
                    "frames": lengths[row],
                    "maximum_state_restore_error": maximum_error,
                    "state_restore_position_precision": "max(1e-5m, adjacent float32 spacing)",
                },
            )
        _json_dump(
            args.output_dir / "summary.json",
            {
                "episode_seeds": [episode["seed"] for episode in episodes],
                "physics_steps": 0,
                "mode": "camera_replay",
                "maximum_state_restore_error": maximum_error,
                "state_restore_position_precision": "max(1e-5m, adjacent float32 spacing)",
            },
        )
        get_stop_request().raise_if_requested()
    finally:
        for recorder in instance_recorders:
            recorder.finish()
        for group in encoders:
            for encoder in group.values():
                encoder.close()
