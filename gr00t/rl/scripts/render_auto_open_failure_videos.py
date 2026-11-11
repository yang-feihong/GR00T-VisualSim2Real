"""Diagnostic six-camera videos from accepted or quarantined canonical states.

This tool never writes a formal dataset, steps physics, or runs a controller.
Cases JSON: [{"source_dataset": "...", "seed": 1700, "tag": "...",
              "start_frame": 0, "stop_frame": 3000, "sample_stride": 2}].
Frame intervals are half-open; omitted bounds include the entire recording.
"""

import hashlib
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/visual_wholebody_lowlevel"))

import numpy as np
import torch

from gr00t.rl.auto_open.cli import _default_paths, _parser
from legged_gym.utils.isaaclab_app import launch_app


def load_case(case):
    import pyarrow.parquet as pq

    root = Path(case["source_dataset"]).resolve()
    seed = int(case["seed"])
    shard = root / "shards" / f"episode-seed{seed}"
    audits = [p for p in shard.rglob("*.parquet") if "raw_audit" in p.parts]
    if len(audits) != 1:
        raise ValueError(f"expected exactly one raw audit for seed {seed}: {audits}")
    metadata_paths = list(root.glob(f"logs/rank*-control/seed_{seed}/metadata.json"))
    if len(metadata_paths) != 1:
        raise ValueError(f"missing unique controller metadata for seed {seed}")
    metadata = json.loads(metadata_paths[0].read_text())
    provenance = json.loads((shard / "meta/simulation_provenance.json").read_text())
    episode = {"provenance": next(iter(provenance["episodes"].values()))}
    return audits[0], pq.read_table(audits[0]), metadata, episode


def main():
    parser = _parser()
    parser.add_argument("--cases_json", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads(args.cases_json.read_text())
    loaded = [load_case(case) for case in cases]
    seeds = [int(case["seed"]) for case in cases]
    if not cases or len(set(seeds)) != len(seeds):
        raise ValueError("each render batch must contain distinct seeds")
    args.seed = seeds[0]
    args.episode_seeds = seeds
    args.num_envs = args.batched_envs = len(cases)
    args.env_spacing = 8.0
    args.collection_camera_mode = "six"
    args.disable_rgb_cameras = False
    args.standard_dataset_dir = args.output_dir / "camera_config"
    args.rgb_camera_shared_sidecar = True
    args.rgb_camera_sidecar_pool_size = len(cases)
    args.doorman_source_asset_snapshots = [item[3]["provenance"]["door_asset"] for item in loaded]
    room_records=[item[3]['provenance'].get('vlnverse_doorway') for item in loaded]
    if any(record is not None for record in room_records):
        if not all(record is not None for record in room_records):
            raise ValueError('Render batches cannot mix native rooms and Doorman scenes')
        from gr00t.rl.vlnverse_doors.runtime import recorded_motion
        motions=[recorded_motion(record,item[3]['provenance']) for record,item in zip(room_records,loaded)]
        if len(set(motions))!=1:
            raise ValueError('Render native push and pull cases in separate batches')
        args.door_scene='vlnverse';args.door_motion=motions[0]
        args.vlnverse_source_doorways=room_records
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _default_paths(args)
    app = launch_app(args)
    try:
        render(args, cases, loaded)
        if args.headless:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
    finally:
        app.close()


def render(args, cases, loaded):
    import av
    import cv2
    from legged_gym.scripts.manip_loco_interface import ManipLoco_Policy
    from gr00t.rl.auto_open.replay import _assert_source_scene, _joint_index, _table_mapping
    from gr00t.rl.data_collection.auto_open_standard import B2_JOINT_NAMES, SIX_CAMERA_NAMES

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    from gr00t.rl.auto_open.robot_appearance import configure_door_arm_appearances,apply_door_arm_appearances
    seeds=[int(case['seed']) for case in cases]
    configure_door_arm_appearances(args,seeds,[item[3]['provenance'].get('arm_appearance') for item in loaded],
                                   recorded_baskets=[item[3]['provenance'].get('basket_appearance') for item in loaded])
    runner = ManipLoco_Policy(args)
    apply_door_arm_appearances(args,runner,seeds)
    env = runner.env
    manager = runner.rgb_camera_manager
    manager.set_episode_camera_configs({i: args.episode_camera_configs[int(c["seed"])] for i, c in enumerate(cases)})
    env.reset()
    arm_ids = [list(env.dof_names).index(n) for n in env.arm_joint_names]
    leg_ids = [list(env.dof_names).index(n) for n in B2_JOINT_NAMES]
    gripper_id = int(env.gripper_joint_ids[0].item())
    door_ids = [_joint_index(list(env.door.data.joint_names), n) for n in ("hinge", "handle", "latch")]
    audits, indices, shifts, encoders, reports = [], [], [], [], []
    for i, (case, (source, table, metadata, episode)) in enumerate(zip(cases, loaded)):
        _assert_source_scene(env, i, episode, int(case["seed"]))
        audit = _table_mapping(table)
        audits.append(audit)
        stride = int(case.get("sample_stride", 2))
        start, stop = int(case.get("start_frame", 0)), int(case.get("stop_frame", len(table)))
        if stride < 1 or not 0 <= start < stop <= len(table):
            raise ValueError(f"invalid source interval: {case}")
        frames = list(range(start, stop, stride))
        indices.append(frames)
        state = metadata["robot_state"]
        origin = np.asarray(state["initial_base_pose_w"][:3]) - np.asarray(state["initial_base_pose_env"][:3])
        shifts.append(env.scene.env_origins[i].detach().cpu().numpy() - origin)
        path = args.output_dir / f"{case['tag']}_seed{case['seed']}_six.mp4"
        if path.exists():
            raise FileExistsError(path)
        container = av.open(str(path), "w")
        stream = container.add_stream("libx264", rate=Fraction(50, stride))
        stream.width, stream.height, stream.pix_fmt = 1920, 1056, "yuv420p"
        stream.options = {"crf": "20", "preset": "fast", "threads": "2"}
        encoders.append((container, stream))
        reports.append({"seed": int(case["seed"]), "source_dataset": case["source_dataset"],
                        "source_audit": str(source), "source_audit_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                        "video": str(path), "source_frames": frames, "sample_stride": stride,
                        "fps": 50 / stride, "camera_names": list(SIX_CAMERA_NAMES),
                        "physics_steps_during_replay": 0, "control_invocations_during_replay": 0,
                        "new_release_height_offset_applied": False, "scene_snapshot_verified": True})
    try:
        for tick in range(max(map(len, indices))):
            active = [i for i, frames in enumerate(indices) if tick < len(frames)]
            root = env.robot.data.root_state_w[:, :7].clone()
            root_v = env.robot.data.root_state_w[:, 7:13].clone()
            q, qd = env.robot.data.joint_pos.clone(), env.robot.data.joint_vel.clone()
            door_q, door_qd = env.door.data.joint_pos.clone(), env.door.data.joint_vel.clone()
            for i in active:
                audit, f = audits[i], indices[i][tick]
                root[i, :3] = torch.as_tensor(np.asarray(audit["root_position_world"][f]) + shifts[i], device=env.device)
                root[i, 3:] = torch.as_tensor(np.asarray(audit["root_quaternion_xyzw"][f])[[3, 0, 1, 2]], device=env.device)
                root_v[i, :3] = torch.as_tensor(audit["root_linear_velocity_world"][f], device=env.device)
                root_v[i, 3:] = torch.as_tensor(audit["root_angular_velocity_world"][f], device=env.device)
                for ids, position, velocity in ((arm_ids, "arm_joint_position", "physx_arm_joint_velocity"),
                                                (leg_ids, "b2_joint_position", "b2_joint_velocity")):
                    q[i, ids] = torch.as_tensor(audit[position][f], device=env.device)
                    qd[i, ids] = torch.as_tensor(audit[velocity][f], device=env.device)
                q[i, gripper_id], qd[i, gripper_id] = float(audit["gripper_feedback"][f]), 0.0
                for j, position, velocity in zip(door_ids, ("door_hinge_position", "handle_position", "door_latch_position"),
                                                 ("door_hinge_velocity", "handle_velocity", None)):
                    door_q[i, j] = float(audit[position][f])
                    door_qd[i, j] = float(audit[velocity][f]) if velocity else 0.0
            env.robot.write_root_pose_to_sim(root)
            env.robot.write_root_velocity_to_sim(root_v)
            env.robot.write_joint_state_to_sim(q, qd)
            env.door.write_joint_state_to_sim(door_q, door_qd)
            env.sim.forward()
            env.robot.update(float(env.dt))
            env.door.update(float(env.dt))
            images = manager.render_images_batch(env_ids=active, rig_names=SIX_CAMERA_NAMES)
            for i in active:
                f = indices[i][tick]
                canvas = np.zeros((1056, 1920, 3), dtype=np.uint8)
                for camera, name in enumerate(SIX_CAMERA_NAMES):
                    image = np.asarray(images[i][name][0])
                    if image.shape != (480, 640, 3):
                        raise ValueError(f"unexpected camera dimensions: {name} {image.shape}")
                    y, x = 48 + (camera // 3) * 504, (camera % 3) * 640
                    canvas[y + 24:y + 504, x:x + 640] = image
                    cv2.putText(canvas, name, (x + 8, y + 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                title = f"seed {cases[i]['seed']} | frame {f} | t={f/50:.2f}s | {audits[i]['autoopen_stage'][f]} | door={np.degrees(audits[i]['door_hinge_position'][f]):.1f} deg"
                cv2.putText(canvas, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
                container, stream = encoders[i]
                for packet in stream.encode(av.VideoFrame.from_ndarray(canvas, format="rgb24")):
                    container.mux(packet)
                if tick == len(indices[i]) // 2:
                    cv2.imwrite(str(args.output_dir / f"{cases[i]['tag']}_seed{cases[i]['seed']}_preview.jpg"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            if tick % 100 == 0:
                print(f"[failure-replay] rendered={tick} active={[cases[i]['seed'] for i in active]}", flush=True)
    finally:
        for container, stream in encoders:
            for packet in stream.encode():
                container.mux(packet)
            container.close()
    (args.output_dir / "replay_manifest.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
