"""Physical basket admission, without the external-task camera-distance requirement."""

from pathlib import Path

import numpy as np
import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.pick.admission_policy import SUPPORT_TOLERANCE_M
from gr00t.rl.pick.basket import (
    BasketConfig,
)
from gr00t.rl.pick.grasp_quality import load_grasp_support


class BasketAdmissionInputs:
    """Immutable payload metadata shared by physical and grasp admission checks."""

    def __init__(self, episodes, maximum_objects, device):
        self.hulls = load_basket_payload_hulls(episodes, maximum_objects, device)
        assets = list(dict.fromkeys(e["asset"]["usd_path"] for e in episodes))
        supports = {path: load_grasp_support(path, device) for path in assets}
        self.supports = [supports[e["asset"]["usd_path"]] for e in episodes]


def resample_basket_payloads(
    episodes,
    rows,
    basket,
    attempt,
):
    """One spatial proposal batch; the shared env.reset applies accepted descriptors."""
    from gr00t.rl.robot_control.tensor_metadata import to_host
    from gr00t.rl.pick.basket_layout import sample_layouts

    source = [episodes[row] for row in rows]
    descriptors = [[episode, *episode.get("distractors", [])] for episode in source]
    assets = [[item["asset"] for item in row] for row in descriptors]
    seeds = [int(episode["seed"]) for episode in source]
    attempt_tensor = torch.as_tensor(attempt, device=basket.boxes.device, dtype=torch.int64)
    if attempt_tensor.ndim == 0:
        attempt_tensor = attempt_tensor.expand(len(source))
    if attempt_tensor.shape != (len(source),):
        raise ValueError("Basket resample attempts must match the selected rows")
    seed_tensor = (
        torch.tensor(seeds, device=basket.boxes.device, dtype=torch.int64)
        + attempt_tensor * 0x4241534B
    ) & 0x7FFFFFFFFFFFFFFF
    gaps = [
        [episode["basket_sampling"]["object_gap_m"], episode["basket_sampling"]["wall_gap_m"]]
        for episode in source
    ]
    layouts, tensors = sample_layouts(
        assets,
        basket,
        seeds,
        BasketConfig(),
        counts=list(map(len, assets)),
        gaps=gaps,
        return_tensors=True,
        randomization_seeds=seed_tensor,
    )
    # Transform every payload on device, then transfer just the final descriptors.
    chosen = tensors["chosen"]
    order = torch.arange(chosen.shape[1], device=chosen.device)[None].expand_as(chosen)
    counts = chosen.new_tensor(list(map(len, assets)))
    inverse = torch.full_like(chosen, chosen.shape[1])
    inverse.scatter_reduce_(
        1, chosen, order.masked_fill(order >= counts[:, None], chosen.shape[1]), reduce="amin"
    )
    inverse.clamp_max_(chosen.shape[1] - 1)
    positions = tensors["positions"].gather(1, inverse[..., None].expand(-1, -1, 3))
    yaw = tensors["yaw"].gather(1, inverse)
    height = tensors["height"].gather(1, inverse)
    root = positions.new_tensor(
        [[*e["base_xy"], e["support_z"] - e["support_z_local"]] for e in source]
    )
    heading = positions.new_tensor([e["base_yaw"] for e in source])
    quat = torch.stack(((heading / 2).cos(), heading * 0, heading * 0, (heading / 2).sin()), -1)
    host = to_host(
        {
            "positions": _quat_rotate(quat[:, None], positions) + root[:, None],
            "yaw": yaw + heading[:, None],
            "support_z": height + root[:, 2, None],
            "resample_attempts": attempt_tensor,
            "layout_seeds": seed_tensor,
        }
    )
    results = {}
    for index, (row, layout, original) in enumerate(zip(rows, layouts, descriptors, strict=True)):
        if isinstance(layout, Exception):
            results[row] = layout
            continue
        items, _, diagnostics = layout
        by_name = {item["asset"]["name"]: item for item in items}
        updated = []
        for slot, item in enumerate(original):
            updated.append(
                {
                    **item,
                    **by_name[item["asset"]["name"]],
                    "object_position": host["positions"][index][slot],
                    "object_yaw": host["yaw"][index][slot],
                    "support_z": host["support_z"][index][slot],
                }
            )
        episode = updated[0]
        episode["distractors"] = updated[1:]
        episode["basket_sampling"] = {
            **source[index]["basket_sampling"],
            **diagnostics,
            "target_index": next(
                i
                for i, item in enumerate(items)
                if item["asset"]["name"] == episode["asset"]["name"]
            ),
            "resample_attempt": host["resample_attempts"][index],
            "layout_seed": host["layout_seeds"][index],
        }
        results[row] = episode
    return results


def load_basket_payload_hulls(episodes, maximum_objects, device):
    """Load immutable collider vertices once; all physical predicates stay on-device."""
    descriptors = [[episode, *episode.get("distractors", [])] for episode in episodes]
    if any(len(row) > maximum_objects for row in descriptors):
        raise ValueError("Basket object state capacity omits configured payloads")
    cache = {}
    for row in descriptors:
        for item in row:
            path = Path(item["asset"]["usd_path"]).with_name("collision_support.npy")
            if path not in cache:
                points = np.load(path)
                if points.ndim != 2 or points.shape[1] != 3 or not len(points):
                    raise ValueError(f"Invalid basket collision hull: {path}")
                cache[path] = torch.as_tensor(points, device=device, dtype=torch.float32)
    from gr00t.rl.pick.tensor_rows import pad_device_rows

    paths = list(cache)
    indices = {path: index for index, path in enumerate(paths)}
    empty = next(iter(cache.values())).new_empty(0, 3)
    table, table_mask = pad_device_rows([*cache.values(), empty], fill=torch.nan)
    owner = torch.tensor(
        [
            [
                indices[Path(item["asset"]["usd_path"]).with_name("collision_support.npy")]
                for item in row
            ]
            + [len(paths)] * (maximum_objects - len(row))
            for row in descriptors
        ],
        device=device,
        dtype=torch.long,
    )
    return table[owner], table_mask[owner], owner != len(paths)


def basket_object_checks_batch(basket, state, points, point_mask, payload_mask):
    poses = torch.cat((state["object_state"][:, None], state["distractor_states"]), 1)
    if (
        points.ndim != 4
        or points.shape[:2] != poses.shape[:2]
        or point_mask.shape != points.shape[:-1]
    ):
        raise ValueError("Basket hulls and point masks must match the padded object states")
    if payload_mask.shape != poses.shape[:2]:
        raise ValueError("Basket object mask must match the padded object states")
    valid_points = point_mask & payload_mask[..., None]
    world = _quat_rotate(poses[..., None, 3:7], torch.where(valid_points[..., None], points, 0))
    world += poses[..., None, :3]
    root = state["root_states"]
    inverse = root[:, 3:7].clone()
    inverse[:, 1:] *= -1
    local = _quat_rotate(inverse[:, None, None], world - root[:, None, None, :3])
    low = local.masked_fill(~valid_points[..., None], torch.inf).amin(-2)
    high = local.masked_fill(~valid_points[..., None], -torch.inf).amax(-2)
    margins = torch.minimum(
        low[..., :2] - basket.floor_lower[:2], basket.floor_upper[:2] - high[..., :2]
    ).amin(-1)
    centers = _quat_rotate(inverse[:, None], poses[..., :3] - root[:, None, :3])
    xy = torch.where(payload_mask[..., None], centers[..., :2], 0)
    height, normal_z = basket.support(xy)
    errors = low[..., 2] - height
    checks = {
        "all_objects_inside_basket": ((margins >= 0) & valid_points.any(-1) | ~payload_mask).all(
            -1
        ),
        "all_objects_supported": ((errors.abs() < SUPPORT_TOLERANCE_M) & (normal_z > 0.97) & valid_points.any(-1) | ~payload_mask).all(
            -1
        ),
    }
    return checks, {
        "object_wall_margin_m": margins.masked_fill(~payload_mask, torch.nan),
        "object_support_error_m": errors.masked_fill(~payload_mask, torch.nan),
    }
