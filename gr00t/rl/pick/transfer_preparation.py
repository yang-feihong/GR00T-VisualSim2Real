"""Prepare both pick/place directions using external support and spawn sampling."""

import copy

import torch

from gr00t.rl.auto_open.arm_model import read_arm_joint_limits
from gr00t.rl.auto_open.planning_geometry import _quat_rotate
from gr00t.rl.auto_open.tensor_metadata import to_host
from gr00t.rl.pick.asset_library import episode_asset_pool, materialize_variant
from gr00t.rl.pick.basket import BasketConfig, BasketGeometry
from gr00t.rl.pick.basket_layout import sample_layouts
from gr00t.rl.pick.external_preparation import prepare_external_batch
from gr00t.rl.pick.prepare import NoValidInitialScene
from gr00t.rl.pick.task_config import INITIAL_ARM_NOISE_RAD, MIDDLE_PRESET, initial_middle_joints
from gr00t.rl.utils.b2z1_asset import ROBOT_URDF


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
        target_placement_profile="basket" if task == "basket" else None,
        include_distractors=task == "external",
        **options,
    )
    accepted = [seed for seed in seeds if not isinstance(prepared[seed], NoValidInitialScene)]
    if not accepted:
        return prepared
    # One GPU vector for every episode's initial posture, including large seeds.
    device = scene_cache.geometry.device
    limits = torch.tensor(read_arm_joint_limits(ROBOT_URDF).copy(), device=device)
    joints = to_host(initial_middle_joints(accepted, limits))
    for index, seed in enumerate(accepted):
        episode = prepared[seed]
        episode.update(
            pick_operation="pick_place",
            task_type="pick_" + task,
            external_support=external_support_descriptor(episode),
            arm_preset=list(MIDDLE_PRESET),
            initial_arm_joints=joints[index],
            arm_joint_noise_rad=INITIAL_ARM_NOISE_RAD,
        )
    if task == "external":
        return prepared
    basket = BasketGeometry.from_robot_usd(device=str(device))
    pools = {}
    for seed in accepted:
        target = prepared[seed]["asset"]
        pool = episode_asset_pool(seed, placement_profile="basket")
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
