"""Prepare both pick/place directions using external support and spawn sampling."""

import copy
from pathlib import Path

import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.robot_control.tensor_metadata import to_host
from gr00t.rl.pick.asset_library import episode_asset_pool, materialize_variant
from gr00t.rl.pick.basket import BasketConfig, BasketGeometry
from gr00t.rl.pick.basket_layout import sample_layouts
from gr00t.rl.pick.external_preparation import prepare_external_batch
from gr00t.rl.pick.prepare import NoValidInitialScene


def external_support_descriptor(episode):
    return {
        key: copy.deepcopy(episode[key])
        for key in ("object_position", "object_yaw", "support_z", "support_type", "support_kind")
        if key in episode
    }


def prepare_transfer_batch(seeds, scenes_root, scene_cache, *, task, **options):
    if task not in ("external", "basket"):
        raise ValueError("Pick/place requires external or basket direction")
    if not seeds:
        return {}
    prepared = prepare_external_batch(
        seeds,
        scenes_root,
        scene_cache,
        include_distractors=task == "external",
        **options,
    )
    accepted = [seed for seed in seeds if not isinstance(prepared[seed], NoValidInitialScene)]
    if not accepted:
        return prepared
    # Keep the posture already used by shared external sampling and spawn checks.
    device = scene_cache.geometry.device
    for seed in accepted:
        episode = prepared[seed]
        episode.update(
            pick_operation="pick_place",
            task_type="pick_" + task,
            external_support=external_support_descriptor(episode),
        )
    if task == "external":
        return prepared
    basket = BasketGeometry.from_robot_usd(device=str(device))
    pools = {}
    for seed in accepted:
        target = prepared[seed]["asset"]
        pool = episode_asset_pool(seed)
        pools[seed] = [
            target,
            *[
                a
                for a in pool
                if a["name"] != target["name"]
                and a.get("category", a["name"]) != target.get("category", target["name"])
            ],
        ]
    pending = accepted
    config = BasketConfig()
    for attempt in range(16):
        if not pending:
            break
        layouts = sample_layouts(
            [pools[seed] for seed in pending],
            basket,
            [(seed + attempt * 0x4C41594F) % (2**63) for seed in pending],
            config,
            required_target_names=[prepared[seed]["asset"]["name"] for seed in pending],
        )
        valid = [
            i for i, layout in enumerate(layouts) if not isinstance(layout, NoValidInitialScene)
        ]
        if valid:
            active = [pending[i] for i in valid]
            payloads = [layouts[i][0] for i in valid]
            roots = basket.boxes.new_zeros(len(active), 13)
            roots[:, :2] = roots.new_tensor([prepared[s]["base_xy"] for s in active])
            roots[:, 2] = 0.55
            yaw = roots.new_tensor([prepared[s]["base_yaw"] for s in active])
            roots[:, 3], roots[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
            width = config.max_objects
            positions = roots.new_tensor(
                [
                    [d["basket_local_position"] for d in row] + [[0, 0, 0]] * (width - len(row))
                    for row in payloads
                ]
            )
            local_yaw = roots.new_tensor(
                [
                    [d["basket_local_yaw"] for d in row] + [0] * (width - len(row))
                    for row in payloads
                ]
            )
            supports = roots.new_tensor(
                [[d["support_z_local"] for d in row] + [0] * (width - len(row)) for row in payloads]
            )
            host = to_host(
                {
                    "positions": _quat_rotate(roots[:, None, 3:7], positions) + roots[:, None, :3],
                    "yaw": local_yaw + yaw[:, None],
                    "support": supports + roots[:, 2, None],
                }
            )
            for row, index in enumerate(valid):
                seed = pending[index]
                layout, target_index, diagnostics = layouts[index]
                for slot, descriptor in enumerate(layout):
                    if "_variant_source" in descriptor["asset"]:
                        descriptor["asset"] = materialize_variant(descriptor["asset"], seed, slot)
                    descriptor.update(
                        object_position=host["positions"][row][slot],
                        object_yaw=host["yaw"][row][slot],
                        support_z=host["support"][row][slot],
                    )
                prepared[seed].update(
                    **layout[target_index],
                    task_type="pick_basket",
                    distractors=[d for slot, d in enumerate(layout) if slot != target_index],
                    basket_sampling=diagnostics,
                    initial_admission_required=True,
                )
        pending = [s for i, s in enumerate(pending) if i not in valid]
    for seed in pending:
        prepared[seed] = NoValidInitialScene("basket_transfer_has_no_supported_initial_layout")
    return prepared


def reinitialize_basket_transfer_batch(episodes, scenes_root, scene_cache):
    """Rebind imported basket payloads to external-target sampled robot starts."""
    from gr00t.rl.pick.randomization import (
        PickRandomizationConfig, initial_arm_joints, sample_fixed_approach_batch,
    )
    from gr00t.rl.pick.spawn_collision import SpawnCollision
    from gr00t.rl.pick.task_config import MIDDLE_PRESET
    from gr00t.rl.scene.occupancy import NoSafeRobotSpawn, prepare_scene_occupancies
    from gr00t.rl.simulator.isaacsim.vlnverse_scene import discover_vlnverse_scenes

    if not episodes:
        return {}
    records = {record.scene_id: record for record in discover_vlnverse_scenes(scenes_root)}
    groups, results = {}, {}
    for episode in episodes:
        groups.setdefault(episode['scene_id'], []).append(episode)
    maps = prepare_scene_occupancies(
        dict(usd_path=records[scene_id].usd_path) for scene_id in groups
    )
    config = PickRandomizationConfig()
    cache_root = Path(__file__).resolve().parents[3] / 'datasets/pick/.cache/geometry'
    for (scene_id, group), scene_map in zip(groups.items(), maps, strict=True):
        record = records[scene_id]
        seeds = [item.get('randomization_attempt_seed', item['seed']) for item in group]
        try:
            if isinstance(scene_map, Exception):
                raise scene_map
            geometry = scene_cache.get(record, cache_root)
            targets = [item['external_support'] for item in group]
            candidates = sample_fixed_approach_batch(record, geometry, seeds, targets, config)
            # A placement point has no external object to collide with.
            SpawnCollision(geometry, seeds, config).filter_candidates(
                candidates, [item['asset'] for item in group], include_target=False,
            )
        except NoSafeRobotSpawn as error:
            for item in group:
                results[item['seed']] = NoValidInitialScene(str(error))
            continue
        valid = torch.stack([row['checks']['valid'] for row in candidates])
        priority = torch.stack([row['selection_priority'] for row in candidates])
        selected = priority.masked_fill(~valid, torch.inf).argmin(-1)
        owners = torch.arange(len(group), device=valid.device)
        fields = ('base_xy', 'base_yaw', 'station_xy', 'station_yaw', 'camera_distance', 'heading_error')
        host = to_host(dict(
            valid=valid.any(-1), index=selected,
            fields={key: torch.stack([row[key] for row in candidates])[owners, selected] for key in fields},
            checks={key: torch.stack([row['checks'][key] for row in candidates])[owners, selected]
                    for key in candidates[0]['checks']},
            counts={key: torch.stack([row['checks'][key] for row in candidates]).sum(-1)
                    for key in candidates[0]['checks']},
            joints=initial_arm_joints(seeds, geometry.device, config),
        ))
        for row, original in enumerate(group):
            if not host['valid'][row]:
                results[original['seed']] = NoValidInitialScene(
                    'no_valid_external_placement_approach_start',
                    {'scene': scene_id, 'counts': {key: value[row] for key, value in host['counts'].items()}},
                )
                continue
            episode = copy.deepcopy(original)
            values = {key: value[row] for key, value in host['fields'].items()}
            episode.update(
                **{key: values[key] for key in ('base_xy', 'base_yaw', 'station_xy', 'station_yaw')},
                camera_distance_m=values['camera_distance'], heading_error_rad=values['heading_error'],
                arm_preset=list(MIDDLE_PRESET), arm_joint_noise_rad=config.arm_joint_noise_rad,
                initial_arm_joints=host['joints'][row], candidate_index=host['index'][row],
                checks={key: value[row] for key, value in host['checks'].items()},
                candidate_counts={key: value[row] for key, value in host['counts'].items()},
                initial_admission_required=True,
            )
            # Preserve every payload's basket-local pose while relocating the base.
            descriptors = [episode, *episode.get('distractors', [])]
            old_yaw = torch.tensor(original['base_yaw'], device=geometry.device, dtype=torch.float32)
            yaw = old_yaw.new_tensor(episode['base_yaw'])
            old_q = torch.stack(((old_yaw/2).cos(), old_yaw*0, old_yaw*0, (old_yaw/2).sin()))
            new_q = torch.stack(((yaw/2).cos(), yaw*0, yaw*0, (yaw/2).sin()))
            old_root = old_yaw.new_tensor([*original['base_xy'], .55])
            new_root = old_yaw.new_tensor([*episode['base_xy'], .55])
            inverse = old_q.clone(); inverse[1:] *= -1
            local = _quat_rotate(inverse[None], old_yaw.new_tensor([item['object_position'] for item in descriptors])-old_root)
            local = torch.stack([local.new_tensor(item['basket_local_position'])
                                 if 'basket_local_position' in item else local[i]
                                 for i, item in enumerate(descriptors)])
            positions = to_host(_quat_rotate(new_q[None], local)+new_root)
            delta = episode['base_yaw']-original['base_yaw']
            for item, position in zip(descriptors, positions, strict=True):
                item['object_position'] = position
                item['object_yaw'] = (item['basket_local_yaw']+episode['base_yaw']
                                      if 'basket_local_yaw' in item else item['object_yaw']+delta)
                if 'support_z_local' in item:
                    item['support_z'] = .55+item['support_z_local']
            results[episode['seed']] = episode
    return results
