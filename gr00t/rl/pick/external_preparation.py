"""Prepare a rank's external tasks with scene-grouped GPU placement queries."""

from pathlib import Path
from gr00t.rl.data_collection.output_layout import data_root

import numpy as np

from gr00t.rl.pick.asset_library import (
    episode_asset_pool,
    installed_assets,
    materialize_variant,
    target_asset_eligible,
    target_shape_eligible,
)
from gr00t.rl.pick.distractors import sample_nearby_objects_batch, target_semantics
from gr00t.rl.pick.prepare import NoValidInitialScene
from gr00t.rl.pick.randomization import (
    NoSafeRobotSpawn,
    PickRandomizationConfig,
    sample_candidates_batch,
    select_and_serialize_batch,
)
from gr00t.rl.simulator.isaacsim.vlnverse_selection import scene_selection_metadata
from gr00t.rl.pick.scene_selection import select_pick_scene
from gr00t.rl.pick.spawn_collision import SpawnCollision
from gr00t.rl.simulator.isaacsim.vlnverse_scene import discover_vlnverse_scenes


def prepare_external_batch(
    seeds,
    scenes_root,
    scene_cache,
    *,
    scene_id=None,
    support="any",
    asset_name=None,
    fixed_asset=None,
    distractor_assets=None,
    target_placement_profile=None,
    include_distractors=True,
    sampling_config=None,
    assets_by_seed=None,
):
    from gr00t.rl.pick.semantic_sampling_config import load_sampling_config
    config = PickRandomizationConfig(semantic_sampling=load_sampling_config(sampling_config), support_request=support)
    records = discover_vlnverse_scenes(scenes_root, scene_ids=[scene_id] if scene_id else None)
    groups, results = {}, {}
    cache_root = data_root('pick_external') / '.cache/geometry'
    fixed = None
    if asset_name:
        fixed = next((a for a in installed_assets() if a["name"] == asset_name), None)
        if fixed is None:
            raise ValueError(f"Pick asset is not installed or outside the dimension rule: {asset_name}")
    explicit_target = fixed_asset if fixed_asset is not None else fixed
    if explicit_target is not None and not target_shape_eligible(
        explicit_target.get("intrinsic_size_m", explicit_target.get("size_m", []))
    ):
        raise ValueError(
            f"Pick asset needs two dimensions in the grasp width range: {explicit_target['name']}"
        )
    if explicit_target is not None and not target_asset_eligible(explicit_target):
        raise ValueError(f"Pick asset is ineligible under dimension/4-pose/85% benchmark rules: {explicit_target['name']}")
    for seed in seeds:
        pool = (
            [assets_by_seed[seed]]
            if assets_by_seed is not None and not include_distractors
            else [fixed_asset, *distractor_assets]
            if fixed_asset is not None and distractor_assets is not None
            else episode_asset_pool(seed)
        )
        eligible = [a for a in pool if target_asset_eligible(a)]
        if not eligible:
            results[seed] = NoValidInitialScene(
                "No targets pass the dimension/4-pose/85% benchmark rules"
            )
            continue
        random = np.random.default_rng(np.random.SeedSequence([seed, 0x5049434B]))
        if assets_by_seed is not None:
            asset = dict(assets_by_seed[seed])
        elif fixed_asset is not None:
            asset = dict(fixed_asset)
        else:
            source = fixed if fixed is not None else eligible[int(random.integers(len(eligible)))]
            asset = materialize_variant(source, seed)
        if not records:
            results[seed] = NoValidInitialScene(f"No valid initial scene for seed={seed}")
            continue
        record = select_pick_scene(records, seed)
        groups.setdefault(record.scene_id, (record, []))[1].append(
            (seed, asset, pool, eligible, random)
        )
    from gr00t.rl.scene.occupancy import prepare_scene_occupancies
    maps = prepare_scene_occupancies(dict(usd_path=r.usd_path) for r, _ in groups.values())
    for (record, group), scene_map in zip(groups.values(), maps, strict=True):
        geometry = scene_cache.get(record, cache_root)
        group_seeds = [seed for seed, *_ in group]
        assets = [asset for _, asset, *_ in group]
        try:
            if isinstance(scene_map, Exception):
                raise scene_map
            candidates = sample_candidates_batch(record, assets, geometry, group_seeds, config)
            spawn = SpawnCollision(geometry, group_seeds, config)
            spawn.filter_candidates(candidates, assets)
            episodes, counts = select_and_serialize_batch(
                candidates, record, assets, group_seeds, [support] * len(group), config
            )
        except NoSafeRobotSpawn as error:
            for seed in group_seeds:
                results[seed] = NoValidInitialScene(f"No valid initial scene: {error}")
            continue
        accepted = []
        for index, (episode, context) in enumerate(zip(episodes, group, strict=True)):
            seed, _, pool, eligible, _ = context
            if episode is None:
                results[seed] = NoValidInitialScene(
                    "No valid initial scene in GPU placement batch",
                    {"scene": record.scene_id, "support_semantic": candidates[index].get("sampled_semantic"),
                     "support_sampling_config": config.semantic_sampling.serialize(),
                     "counts": {k: v[index] for k, v in counts.items()}},
                )
                continue
            episode.update(
                target_asset_sampling={
                    "policy": "two_dimensions_in_grasp_width_range_and_explicit_target_exclusions",
                    "eligible_instances": len(eligible),
                    "eligible_categories": len({a.get("category", a["name"]) for a in eligible}),
                    "non_target_assets_retained": True,
                },
                scene_rejections=[],
                geometry_cache_root=str(cache_root),
                scene_selection=scene_selection_metadata(seed, fixed=scene_id is not None),
                candidate_selection_policy="semantic_category_then_per_pair_region_gpu_priority_v3",
            )
            accepted.append((episode, pool if distractor_assets is None else distractor_assets))
        if not accepted:
            continue
        objects = sample_nearby_objects_batch(
            [episode for episode, _ in accepted],
            [pool for _, pool in accepted],
            geometry,
            counts=(
                [0] * len(accepted)
                if not include_distractors
                else None
                if distractor_assets is None
                else [len(distractor_assets)] * len(accepted)
            ),
            fixed_sequence=distractor_assets is not None,
            spawn_collision=spawn,
        )
        for (episode, _), (distractors, sampling) in zip(accepted, objects, strict=True):
            seed = episode["seed"]
            if distractor_assets is not None and len(distractors) != len(distractor_assets):
                results[seed] = NoValidInitialScene(
                    "Installed distractor assets have no complete supported placement", sampling
                )
                continue
            for item in distractors:
                if "_variant_source" in item["asset"]:
                    item["asset"] = materialize_variant(item["asset"], seed)
            episode.update(
                target_semantics=target_semantics(episode),
                distractors=distractors,
                distractor_sampling=sampling,
            )
            results[seed] = episode
    return results
