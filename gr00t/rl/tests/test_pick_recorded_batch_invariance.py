"""Recorded observations test GPU planning independence without simulating physics."""

import json
from pathlib import Path

import torch


def _recorded_batch(root, *, count=8, frame=0):
    from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
    from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry
    from gr00t.rl.pick.collision import ArmCollisionSamples
    from gr00t.rl.pick.gaze import sample_approach_offsets_batch
    from gr00t.rl.scene.geometry_views import TranslatedGeometry
    from gr00t.rl.pick.grasp_quality import load_grasp_support
    from gr00t.rl.scene.scene_geometry import read_scene_triangles, static_scene_geometry
    from gr00t.rl.pick.scene_object_geometry import SceneObjectGeometryBatch
    from gr00t.rl.pick.tensor_rows import pad_device_rows
    from gr00t.rl.utils.b2z1_asset import ROBOT_URDF

    available = sorted(
        root.glob("logs/rank*-control/seed_*/control_record.pt"),
        key=lambda path: int(path.parent.name.removeprefix("seed_")),
    )
    if count < 2 or len(available) < count:
        raise ValueError("Recorded batch regression has too few completed records")
    paths = [available[i * (len(available) - 1) // (count - 1)] for i in range(count)]
    episodes = [json.loads(path.with_name("episode.json").read_text()) for path in paths]
    records = [torch.load(path, weights_only=False)["pre"] for path in paths]
    state = {
        key: torch.stack([record[key][frame] for record in records]).cuda()
        for key in ("root_states", "object_state", "dof_pos", "ee_orn", "ee_pos")
    }
    state["distractor_states"], _ = pad_device_rows(
        [record["distractor_states"][frame].cuda() for record in records]
    )
    state["episode_seed"] = torch.tensor([e["seed"] for e in episodes], device="cuda")
    state["support_z"] = state["object_state"].new_tensor([e["support_z"] for e in episodes])
    state["on_floor"] = torch.tensor(
        [e["support_type"] == "floor" for e in episodes], device="cuda"
    )
    destination = state["object_state"].new_tensor(
        [[*e["station_xy"], e["station_yaw"]] for e in episodes]
    )
    destination[:, 2] += sample_approach_offsets_batch([e["seed"] for e in episodes], "cuda")[:, 0]
    sizes = destination.new_tensor(
        [e["asset"].get("intrinsic_size_m", e["asset"]["size_m"]) for e in episodes]
    )
    support, mask = pad_device_rows(
        [load_grasp_support(e["asset"]["usd_path"], "cuda") for e in episodes]
    )
    rooms, views = {}, []
    for episode in episodes:
        path = episode["scene_usd_path"]
        if path not in rooms:
            points, faces, labels = read_scene_triangles(
                Path(path), Path(episode["geometry_cache_root"]), return_labels=True
            )
            rooms[path] = static_scene_geometry(
                points, faces, "cuda", labels=labels, backend="native", ground_plane_z_m=0.0
            )
        views.append(
            TranslatedGeometry(rooms[path], destination.new_tensor(episode["batch_scene_origin_m"]))
        )
    geometry = SceneObjectGeometryBatch(episodes, BatchedSceneGeometry.from_views(views)).update(
        state
    )
    model = torch.load(paths[0].with_name("collision_model.pt"), weights_only=False)
    collision = ArmCollisionSamples.__new__(ArmCollisionSamples)
    collision.parts = [(i, points.cuda()) for i, points in model["parts"]]
    collision.gripper_surface = [points.cuda() for points in model["gripper_surface"]]
    collision.arm_joint_ids = model["arm_joint_ids"].cuda()
    limits = torch.tensor(
        read_arm_joint_limits(ROBOT_URDF).copy(), device="cuda", dtype=torch.float32
    )
    return state, destination, sizes, support, mask, geometry, collision, limits
