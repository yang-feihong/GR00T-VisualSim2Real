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
from gr00t.rl.pick.transfer_inputs import support_binding, validate_transfer_input


def external_support_descriptor(episode):
    descriptor = {
        key: copy.deepcopy(episode[key])
        for key in ("object_position", "object_yaw", "support_z", "support_type", "support_kind", "support_semantic", "support_sampling_config", "support_request")
        if key in episode
    }
    descriptor["input_binding"] = support_binding(episode)
    return descriptor


def prepare_transfer_batch(seeds, scenes_root, scene_cache, *, task, **options):
    if task not in ("external", "basket", "place_external"):
        raise ValueError("Pick/place requires external or basket direction")
    if not seeds:
        return {}
    held = task == "place_external"
    templates = {}
    if held:
        from gr00t.rl.pick.held_initialization import held_assets
        try:
            assets, templates = held_assets(seeds, scenes_root, options.get("asset_name"))
        except NoValidInitialScene as error:
            return dict.fromkeys(seeds, error)
        options["assets_by_seed"] = assets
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
    for seed in accepted:
        episode = prepared[seed]
        episode.update(
            pick_operation="place_only" if held else "pick_place",
            task_type="place_external" if held else "pick_" + task,
            external_support=external_support_descriptor(episode),
        )
    if held:
        from gr00t.rl.pick.held_initialization import initialize_held_episode
        for seed in accepted:
            initialize_held_episode(prepared[seed], templates[seed])
            validate_transfer_input(prepared[seed], task=task)
        return prepared
    if task == "external":
        for seed in accepted:
            validate_transfer_input(prepared[seed], task=task)
        return prepared
    device = scene_cache.geometry.device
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
                prepared[seed].pop("support_semantic",None)
                validate_transfer_input(prepared[seed], task=task)
        pending = [s for i, s in enumerate(pending) if i not in valid]
    for seed in pending:
        prepared[seed] = NoValidInitialScene("basket_transfer_has_no_supported_initial_layout")
    return prepared
