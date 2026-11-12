"""Batched basket placement using the deployed floor and wall collision geometry."""

import math

import torch

from gr00t.rl.robot_control.tensor_metadata import to_host
from gr00t.rl.pick.asset_library import target_asset_eligible


def sample_layouts(
    asset_rows,
    basket,
    seeds,
    config,
    *,
    counts=None,
    gaps=None,
    return_tensors=False,
    randomization_seeds=None,
    required_target_names=None,
):
    from gr00t.rl.pick.basket import NoValidBasketLayout

    if len(asset_rows) != len(seeds) or not seeds:
        raise ValueError("Basket layouts require matching nonempty seed and asset rows")
    counts = [None] * len(seeds) if counts is None else counts
    if len(counts) != len(seeds):
        raise ValueError("Basket layout counts must match seeds")
    if required_target_names is not None:
        if len(required_target_names) != len(seeds) or any(
            sum(a["name"] == name for a in assets) != 1
            for assets, name in zip(asset_rows, required_target_names, strict=True)
        ):
            raise ValueError("Each requested basket target must occur once in its asset row")
    # A partner's object count must not change this seed's random stream stride.
    width = config.max_objects
    from gr00t.rl.robot_control.tensor_random import episode_uniform

    for assets, count in zip(asset_rows, counts, strict=True):
        maximum = min(config.max_objects, len(assets))
        if not assets or len({a["name"] for a in assets}) != len(assets):
            raise ValueError("Basket asset categories must be nonempty and unique")
        if not 1 <= config.min_objects <= maximum:
            raise ValueError("Invalid basket object count range")
        if count is not None and not config.min_objects <= count <= maximum:
            raise ValueError("Requested basket object count outside configured range")
    device = basket.boxes.device
    if randomization_seeds is None:
        seed_tensor = torch.tensor(seeds, device=device, dtype=torch.int64)
    else:
        seed_tensor = randomization_seeds
        if (
            not torch.is_tensor(seed_tensor)
            or seed_tensor.shape != (len(seeds),)
            or seed_tensor.dtype != torch.int64
            or seed_tensor.device != device
        ):
            raise ValueError(
                "Layout randomization seeds must be an aligned device-side int64 vector"
            )
    asset_counts = torch.tensor(list(map(len, asset_rows)), device=device)
    table_width = max(width, max(map(len, asset_rows)))
    size_table = basket.boxes.new_tensor(
        [
            [asset["size_m"] for asset in assets] + [[0, 0, 0]] * (table_width - len(assets))
            for assets in asset_rows
        ]
    )
    priority = episode_uniform(seed_tensor, 0x5045524D, table_width, 1)[..., 0]
    if required_target_names is not None:
        required = torch.tensor(
            [
                [a["name"] for a in assets].index(name)
                for assets, name in zip(asset_rows, required_target_names, strict=True)
            ],
            device=device,
        )
        priority.scatter_(1, required[:, None], -1)
    slots = torch.arange(table_width, device=device)
    chosen = priority.masked_fill(slots[None] >= asset_counts[:, None], torch.inf).argsort(
        dim=-1, stable=True
    )[:, :width]
    chosen = torch.where(chosen < asset_counts[:, None], chosen, 0)
    sizes = size_table.gather(1, chosen[..., None].expand(-1, -1, 3))
    random = episode_uniform(seed_tensor, 0x4C41594F, config.placement_candidates * width, 3)
    random = random.reshape(len(seeds), config.placement_candidates, width, 3)
    selection = episode_uniform(seed_tensor, 0x53454C45, 1, 3)[:, 0]
    requested = asset_counts.new_tensor([-1 if count is None else count for count in counts])
    maximum = asset_counts.clamp_max(config.max_objects)
    sampled_count = (
        config.min_objects + (selection[:, 2] * (maximum - config.min_objects + 1)).long()
    )
    counts_gpu = torch.where(requested < 0, sampled_count, requested)
    mask = torch.arange(width, device=sizes.device)[None] < counts_gpu[:, None]
    yaw = random[..., 2] * (2 * math.pi)
    half = sizes[:, None, :, :2] / 2
    c, s = yaw.cos().abs(), yaw.sin().abs()
    extent = torch.stack(
        (c * half[..., 0] + s * half[..., 1], s * half[..., 0] + c * half[..., 1]), -1
    )
    gap_tensor = sizes.new_tensor(
        gaps if gaps is not None else [[config.object_gap_m, config.wall_gap_m]] * len(seeds)
    )
    low = basket.floor_lower[:2] + extent + gap_tensor[:, None, None, 1, None]
    high = basket.floor_upper[:2] - extent - gap_tensor[:, None, None, 1, None]
    xy = low + random[..., :2] * (high - low)
    height, normal = basket.support(xy)
    corners = (
        xy[..., None, :]
        + xy.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * extent[..., None, :]
    )
    corner_height, corner_normal = basket.support(corners)
    supported = (normal > 0.97) & (corner_normal > 0.97).all(-1)
    supported &= (corner_height - height[..., None]).abs().amax(-1) < 0.003
    supported &= height < basket.rim_z - 0.01
    supported &= (high > low).all(-1)
    delta = (xy[..., :, None, :] - xy[..., None, :, :]).abs()
    separation = (
        delta
        >= (
            extent[..., :, None, :]
            + extent[..., None, :, :]
            + gap_tensor[:, None, None, None, 0, None]
        )
    ).any(-1)
    diagonal = torch.eye(width, device=sizes.device, dtype=torch.bool)
    irrelevant = ~(mask[:, :, None] & mask[:, None, :])
    valid = (supported | ~mask[:, None]).all(-1)
    valid &= (separation | diagonal | irrelevant[:, None]).all(dim=(-1, -2))
    target_table = torch.tensor(
        [
            [target_asset_eligible(asset) for asset in assets]
            + [False] * (table_width - len(assets))
            for assets in asset_rows
        ],
        device=device,
        dtype=torch.bool,
    )
    target_mask = target_table.gather(1, chosen) & mask
    if required_target_names is not None:
        target_mask &= chosen == required[:, None]
    target_count = target_mask.sum(-1)
    target_rank = (selection[:, 1] * target_count).long()
    target = (target_mask.cumsum(-1) > target_rank[:, None]).long().argmax(-1)
    valid &= target_count[:, None] > 0
    valid_count = valid.sum(-1)
    rank = (selection[:, 0] * valid_count).long()
    selected = (valid.cumsum(-1) > rank[:, None]).long().argmax(-1)
    owner = torch.arange(len(seeds), device=sizes.device)
    positions = torch.cat(
        (xy[owner, selected], (height[owner, selected] + sizes[..., 2] / 2 + 0.003)[..., None]), -1
    )
    host = to_host(
        {
            "count": counts_gpu,
            "chosen": chosen,
            "position": positions,
            "yaw": yaw[owner, selected],
            "height": height[owner, selected],
            "valid_count": valid_count,
            "target": target,
            "eligible_target_count": target_count,
            "floor": [basket.floor_lower, basket.floor_upper],
            "rim": basket.rim_z,
            "boxes": basket.boxes,
            "randomization_seeds": seed_tensor,
        }
    )
    results = []
    for row, assets in enumerate(asset_rows):
        count = host["count"][row]
        if not host["valid_count"][row]:
            results.append(
                NoValidBasketLayout(
                    (
                        "Basket layout contains no permitted target"
                        if not host["eligible_target_count"][row]
                        else "No nonpenetrating basket layout in "
                        f"{config.placement_candidates} proposals"
                    ),
                    {
                        "object_count": count,
                        "asset_names": [assets[i]["name"] for i in host["chosen"][row][:count]],
                    },
                )
            )
            continue
        descriptors = [
            {
                "asset": assets[host["chosen"][row][slot]],
                "basket_local_position": host["position"][row][slot],
                "basket_local_yaw": host["yaw"][row][slot],
                "support_type": "basket",
                "support_kind": "basket",
                "support_z_local": host["height"][row][slot],
            }
            for slot in range(count)
        ]
        diagnostics = {
            "proposal_count": config.placement_candidates,
            "valid_count": host["valid_count"][row],
            "target_index": host["target"][row],
            "object_count": count,
            "floor_bounds_local_m": host["floor"],
            "rim_height_local_m": host["rim"],
            "robot_usd": basket.source,
            "collider_corners_local_m": host["boxes"],
            "object_gap_m": config.object_gap_m if gaps is None else gaps[row][0],
            "wall_gap_m": config.wall_gap_m if gaps is None else gaps[row][1],
            "layout_seed": host["randomization_seeds"][row],
        }
        results.append((descriptors, host["target"][row], diagnostics))
    if return_tensors:
        return results, {
            "positions": positions,
            "yaw": yaw[owner, selected],
            "height": height[owner, selected],
            "chosen": chosen,
        }
    return results
