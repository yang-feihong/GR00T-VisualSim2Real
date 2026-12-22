"""Prepare feasible scene/door episodes before importing physical task assets."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from gr00t.rl.robot_control.initialization import sample_initial_joint_positions
from gr00t.rl.robot_control.robot_collision_model import RobotCollisionModel, collider_boxes
from gr00t.rl.envs.door.reset_sampling import pack_door_reset_obstacles, reset_uniform, MIN_DOOR_RESET_SIDE_DISTANCE_M, NoCollisionFreeDoorReset
from gr00t.rl.robot_control.pose_collision import pose_collision_margin, ROUTE_SAMPLING_RESOLUTION_M
from .reset_sampling import sample_room_reset
from .room_geometry import grouped_room_geometries, retain_prepared_rooms, room_variant_key, load_room_grid


def prepare_initialized_records(records, candidates, seeds, cfg, motion):
    """Retain grouped scenes; rejection-sample a target only within its scene.

    This does not change the accepted asset roster or manipulate a simulator.
    Every rejected target and final predicted root pose is recorded per seed.
    """
    from pxr import Usd, UsdPhysics
    from gr00t.rl.utils.b2z1_asset import ROBOT_USD

    device = torch.device(cfg.sim.device)
    scene_ids = {record['scene_id'] for record in records}
    pool = [copy.deepcopy(record) for record in candidates if record['scene_id'] in scene_ids]
    from .runtime import resolve_records, robot_side
    pool = resolve_records(pool)
    from gr00t.rl.scene.occupancy import prepare_scene_occupancies
    from .room_geometry import room_grid_request
    for result in prepare_scene_occupancies(room_grid_request(record) for record in records):
        if isinstance(result, Exception):
            raise result
    groups = grouped_room_geometries(pool, device)
    rooms = {room_variant_key(pool[row]): geometry for geometry, owners in groups for row in owners}
    names = list(cfg.default_joint_angles)
    model = RobotCollisionModel(names, device)
    defaults = torch.tensor([[cfg.default_joint_angles[name] for name in names]] * len(seeds), device=device)
    joints = defaults.clone()
    stage = Usd.Stage.Open(str(ROBOT_USD))
    limits = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            joint = UsdPhysics.RevoluteJoint(prim)
            limits[prim.GetName()] = [np.deg2rad(joint.GetLowerLimitAttr().Get()),
                                      np.deg2rad(joint.GetUpperLimitAttr().Get())]
    arm_names = cfg.arm_joint_names
    arm = [names.index(name) for name in arm_names]
    seed_tensor = torch.tensor(seeds, device=device, dtype=torch.int64)
    joints[:, arm] = sample_initial_joint_positions(
        defaults[:, arm], joints.new_tensor([limits[name] for name in arm_names]),
        delta=float(cfg.doorman_arm_joint_init_delta_rad), margin=float(cfg.doorman_arm_joint_limit_margin_rad),
        uniform=reset_uniform(seed_tensor, len(arm), 65537), episode_seeds=seed_tensor, center=list(cfg.doorman_arm_joint_init_center))
    if cfg.doorman_gripper_joint_init is not None:
        joints[:, names.index('jointGripper')] = float(cfg.doorman_gripper_joint_init)
    packed, grids = {}, {}
    def prepare_batch(candidate, owners):
        asset_id = candidate['asset_id']
        if asset_id not in packed:
            description = json.loads(Path(candidate['native_candidate_result']).read_text())
            asset = Usd.Stage.Open(description['generated_usd'])
            root = asset.GetPrimAtPath(description['assembly']['native_root'])
            parts = collider_boxes(asset, root, relative_to=asset.GetPseudoRoot(), omit_floors=True)
            packed[asset_id] = pack_door_reset_obstacles([(parts, candidate['door_width_m'])], device)
            grids[asset_id] = load_room_grid(candidate)
        obstacles, widths = packed[asset_id]
        rows = torch.tensor(owners, device=device, dtype=torch.long)
        obstacles = tuple(value.expand(len(rows), *value.shape[1:]) for value in obstacles)
        widths = widths.expand(len(rows))
        return sample_room_reset(
            seed_tensor[rows], joints[rows], model, obstacles, widths,
            1. if robot_side(candidate, motion) == 'positive_x' else -1.,
            cfg.doorman_front_camera_offset_xy, float(cfg.doorman_robot_init_height),
            center=candidate['center'], door_yaw=candidate['yaw_rad'], grid=grids[asset_id],
            room=rooms[room_variant_key(candidate)])
    # Original targets sharing a native asset use one batched proposal stream.
    # Exhaustion carries successful rows; never recompute those rows separately.
    original_groups = {}
    for row, candidate in enumerate(records):
        original_groups.setdefault(candidate['asset_id'], []).append(row)
    prepared = {}
    for owners in original_groups.values():
        candidate = records[owners[0]]
        try:
            poses = prepare_batch(candidate, owners)
            accepted = [True]*len(owners)
            error = None
        except NoCollisionFreeDoorReset as failure:
            poses, accepted, error = failure.poses, failure.accepted.cpu().tolist(), failure
        for local, row in enumerate(owners):
            prepared[(candidate['asset_id'], row)] = poses[local:local+1] if accepted[local] else error

    def prepare_candidate(candidate, row, seed):
        key = (candidate['asset_id'], row)
        if key in prepared:
            value = prepared[key]
            if isinstance(value, NoCollisionFreeDoorReset):
                raise value
            return value
        return prepare_batch(candidate, [row])

    chosen = select_initialized_records(records, pool, seeds, prepare_candidate, motion=motion)
    # One handoff to the environment; unused candidate BVHs are released there.
    retain_prepared_rooms(pool, groups, device)
    return chosen


def select_initialized_records(records, candidates, seeds, prepare_candidate, *, motion):
    """Keep original draws where feasible; never leave the seed's grouped scene."""
    from legged_gym.utils.episode_rng import stream_seed
    by_scene = {}
    for record in sorted(candidates, key=lambda record: record['asset_id']):
        by_scene.setdefault(record['scene_id'], []).append(record)
    chosen = []
    margin = pose_collision_margin(torch.empty(0), sampling_margin=ROUTE_SAMPLING_RESOLUTION_M/2).tolist()
    for row, (seed, original) in enumerate(zip(seeds, records)):
        rejected = []
        remaining = {r['asset_id']: r for r in by_scene[original['scene_id']]}
        candidate = copy.deepcopy(original)
        while remaining:
            asset_id = candidate['asset_id']
            remaining.pop(asset_id)
            try:
                pose = prepare_candidate(candidate, row, seed)
            except RuntimeError as error:
                if 'No collision-free door reset after' not in str(error):
                    raise
                rejected.append(dict(asset_id=asset_id, reason=str(error)))
                if not remaining:
                    raise RuntimeError(f'No initializable {motion} door in grouped scene {original["scene_id"]} for seed {seed}; rejected={rejected}') from error
                choices = sorted(remaining.values(), key=lambda record: record['asset_id'])
                index = stream_seed(seed, f'vlnverse_initialization_retry_{len(rejected)}') % len(choices)
                candidate = copy.deepcopy(choices[index])
                candidate['scene_selection'] = copy.deepcopy(original['scene_selection'])
                continue
            candidate['robot_initialization'] = dict(
                proposal_rule='original_half_disk_and_joint_noise_with_collision_and_position_segment_rejection',
                candidate_budget=65536, predicted_pose_scene=pose[0].detach().cpu().tolist(),
                minimum_door_side_distance_m=MIN_DOOR_RESET_SIDE_DISTANCE_M,
                prediction_margin_world_m=margin,
                first_sampled_asset_id=original['asset_id'], rejected_targets=rejected,
                selection_attempts=len(rejected)+1, scene_id_preserved=True)
            chosen.append(candidate)
            if rejected:
                print(f'[initialization] seed={seed} scene={candidate["scene_id"]} target={candidate["atlas_label"]} rejected={len(rejected)}', flush=True)
            break
    return chosen
