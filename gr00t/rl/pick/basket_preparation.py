"""Scene-grouped basket layout and robot spawn preparation on GPU."""

from pathlib import Path
from gr00t.rl.data_collection.output_layout import data_root

import torch

from gr00t.rl.robot_control.arm_model import read_arm_joint_limits
from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.tensor_metadata import to_host
from gr00t.rl.pick.asset_library import episode_asset_pool, materialize_variant, target_asset_eligible
from gr00t.rl.pick.object_admission import POLICY_ID
from gr00t.rl.pick.basket import BASKET_GRASP_CLEARANCE_M, BasketConfig, BasketGeometry
from gr00t.rl.pick.basket_layout import sample_layouts
from gr00t.rl.pick.distractors import target_semantics
from gr00t.rl.pick.prepare import NoValidInitialScene
from gr00t.rl.pick.randomization import NoSafeRobotSpawn, Occupancy, PickRandomizationConfig
from gr00t.rl.simulator.isaacsim.vlnverse_selection import scene_selection_metadata
from gr00t.rl.pick.scene_selection import select_pick_scene
from gr00t.rl.pick.task_config import BACK_PRESET
from gr00t.rl.scene.support_surfaces import support_rays, upward_support
from gr00t.rl.simulator.isaacsim.vlnverse_scene import discover_vlnverse_scenes
from gr00t.rl.utils.b2z1_asset import ROBOT_URDF


def basket_spawn_room_clear(geometry, seeds, joints, xy, yaw, valid):
    from gr00t.rl.pick.spawn_collision import SpawnCollision
    checker = SpawnCollision(geometry, seeds, PickRandomizationConfig(), initial_joints=joints)
    from gr00t.rl.robot_control.initialization_sampling import filter_pose_candidates
    poses=torch.cat((xy,yaw[...,None]),-1)
    return filter_pose_candidates(valid,poses,lambda owners,cols,pose:checker.room_clear(owners,pose))



def prepare_basket_batch(
    seeds,
    scenes_root,
    scene_cache,
    *,
    scene_id=None,
    asset_name=None,
    config=BasketConfig(),
    count=None,
):
    if not seeds:
        return {}
    if asset_name and not target_asset_eligible({"name": asset_name}):
        raise ValueError(f"Pick asset is ineligible under dimension/4-pose/85% benchmark rules: {asset_name}")
    basket = BasketGeometry.from_robot_usd()
    assets = {
        seed: episode_asset_pool(
            seed, names=[asset_name] if asset_name else None
        )
        for seed in seeds
    }
    pending, counts = list(seeds), dict.fromkeys(seeds, count)
    results, layouts, rejections = {}, {}, {seed: [] for seed in seeds}
    # Retry attempts are dependent; each attempt evaluates all remaining seeds together.
    for attempt in range(16):
        if not pending:
            break
        layout_seeds = [(seed + attempt * 0x4C41594F) % (2**63) for seed in pending]
        proposed = sample_layouts(
            [assets[seed] for seed in pending],
            basket,
            layout_seeds,
            config,
            counts=[counts[seed] for seed in pending],
        )
        retry = []
        for seed, layout_seed, proposal in zip(pending, layout_seeds, proposed, strict=True):
            if isinstance(proposal, NoValidInitialScene):
                counts[seed] = proposal.details["object_count"]
                rejections[seed].append(
                    {"layout_seed": layout_seed, "reason": str(proposal), **proposal.details}
                )
                retry.append(seed)
            else:
                layout, selected, diagnostics = proposal
                diagnostics.update(
                    layout_seed=layout_seed,
                    combination_rejections=rejections[seed],
                    asset_admission_policy=POLICY_ID,
                    eligible_asset_category_count=len({a["category"] for a in assets[seed]}),
                    required_gripper_clearance_m=BASKET_GRASP_CLEARANCE_M,
                )
                for slot, item in enumerate(layout):
                    item["asset"] = materialize_variant(item["asset"], seed, slot)
                layouts[seed] = layout, selected, diagnostics
        pending = retry
    for seed in pending:
        results[seed] = NoValidInitialScene(
            "basket_asset_combinations_have_no_nonpenetrating_layout",
            {"object_count": counts[seed], "combination_rejections": rejections[seed]},
        )
    records = discover_vlnverse_scenes(scenes_root, scene_ids=[scene_id] if scene_id else None)
    groups = {}
    for seed in seeds:
        if seed in results:
            continue
        if not records:
            results[seed] = NoValidInitialScene("no_clear_stationary_basket_spawn")
            continue
        record = select_pick_scene(records, seed)
        groups.setdefault(record.scene_id, (record, []))[1].append(seed)
    cache_root = data_root('pick_basket') / '.cache/geometry'
    device = basket.boxes.device
    preset = basket.boxes.new_tensor(BACK_PRESET)
    limits = basket.boxes.new_tensor(read_arm_joint_limits(ROBOT_URDF).copy())
    from gr00t.rl.robot_control.tensor_random import episode_uniform

    from gr00t.rl.scene.occupancy import prepare_scene_occupancies
    maps = prepare_scene_occupancies(dict(usd_path=r.usd_path) for r, _ in groups.values())
    for (record, group), scene_map in zip(groups.values(), maps, strict=True):
        geometry = scene_cache.get(record, cache_root)
        try:
            if isinstance(scene_map, Exception):
                raise scene_map
            occupancy = Occupancy(record, device, PickRandomizationConfig())
        except NoSafeRobotSpawn as error:
            for seed in group:
                results[seed] = NoValidInitialScene(
                    "no_clear_stationary_basket_spawn",
                    {"scene_rejections": [record.scene_id], "reason": str(error)},
                )
            continue

        seed_tensor = torch.tensor(group, device=device, dtype=torch.int64)
        draws = episode_uniform(seed_tensor, 0x4241534B, config.base_candidates, 3)
        from gr00t.rl.robot_control.initialization_sampling import sample_grid_positions, sample_yaws
        xy=sample_grid_positions(occupancy.positions,draws[...,0])
        yaw,priority=sample_yaws(draws[...,1],0.,2*torch.pi),draws[...,2]
        joints = (
            preset
            + (episode_uniform(seed_tensor, 0x41524D, 1, 6)[:, 0] * 2 - 1)
            * config.arm_joint_noise_rad
        ).clamp(limits[:, 0] + 0.001, limits[:, 1] - 0.001)
        from gr00t.rl.robot_control.initialization import mix_initial_preset
        joints = mix_initial_preset(preset, joints, seed_tensor)
        roots = xy.new_zeros(*xy.shape[:2], 13)
        roots[..., :2], roots[..., 2] = xy, 0.55
        roots[..., 3], roots[..., 6] = (yaw / 2).cos(), (yaw / 2).sin()
        local = xy.new_tensor(
            [[0, 0, 0.8], [-0.3, -0.2, 0.8], [-0.3, 0.2, 0.8], [0.4, -0.2, 0.8], [0.4, 0.2, 0.8]]
        )
        overhead = roots[..., None, :3] + _quat_rotate(roots[..., None, 3:7], local)
        ceiling = overhead.clone()
        ceiling[..., 2] += 0.55
        floor = torch.cat((xy, xy.new_full((*xy.shape[:2], 1), 0.2)), -1)
        below = floor.clone()
        below[..., 2] = -0.2
        hit, normal, _ = support_rays(geometry, floor, below)
        valid = geometry.visible(overhead, ceiling).all(-1)
        valid &= (hit[..., 2].abs() < 0.025) & upward_support(normal)
        valid &= basket_spawn_room_clear(geometry, group, joints, xy, yaw, valid)
        from gr00t.rl.robot_control.initialization_sampling import select_pose_candidates
        selected, _ = select_pose_candidates(valid,priority)
        owner = torch.arange(len(group), device=device)
        root = roots[owner, selected]
        payloads = [layouts[seed][0] for seed in group]
        local_positions = root.new_tensor(
            [
                [d["basket_local_position"] for d in row] + [[0, 0, 0]] * (4 - len(row))
                for row in payloads
            ]
        )
        local_yaw = root.new_tensor(
            [[d["basket_local_yaw"] for d in row] + [0] * (4 - len(row)) for row in payloads]
        )
        local_support = root.new_tensor(
            [[d["support_z_local"] for d in row] + [0] * (4 - len(row)) for row in payloads]
        )
        host = to_host(
            {
                "valid": valid.any(-1),
                "xy": root[:, :2],
                "yaw": yaw[owner, selected],
                "position": _quat_rotate(root[:, None, 3:7], local_positions) + root[:, None, :3],
                "object_yaw": local_yaw + yaw[owner, selected, None],
                "support_z": local_support + root[:, 2, None],
                "joints": joints,
                "preset": preset,
            }
        )
        for row, seed in enumerate(group):
            if not host["valid"][row]:
                results[seed] = NoValidInitialScene(
                    "no_clear_stationary_basket_spawn", {"scene_rejections": [record.scene_id]}
                )
                continue
            layout, selected_target, diagnostics = layouts[seed]
            for slot, descriptor in enumerate(layout):
                descriptor.update(
                    object_position=host["position"][row][slot],
                    object_yaw=host["object_yaw"][row][slot],
                    support_z=host["support_z"][row][slot],
                )
            episode = {
                **layout[selected_target],
                "task_type": "pick_basket",
                "seed": seed,
                "scene_id": record.scene_id,
                "scene_usd_path": str(record.usd_path),
                "geometry_cache_root": str(cache_root),
                "base_xy": host["xy"][row],
                "base_yaw": host["yaw"][row],
                "station_xy": host["xy"][row],
                "station_yaw": host["yaw"][row],
                "arm_preset": host["preset"],
                "initial_arm_joints": host["joints"][row],
                "arm_joint_noise_rad": config.arm_joint_noise_rad,
                "distractors": [d for slot, d in enumerate(layout) if slot != selected_target],
                "basket_sampling": diagnostics,
                "scene_rejections": [],
                "scene_selection": scene_selection_metadata(seed, fixed=scene_id is not None),
                "initial_admission_required": True,
            }
            episode["target_semantics"] = target_semantics(episode)
            results[seed] = episode
    return results
