"""Cached whole-robot checks for offline external-pick spawn proposals."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yaml

from gr00t.rl.pick.approach_collision import scene_collision
from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry
from gr00t.rl.robot_control.pose_collision import (
    RobotPoseCollision, rotate_z,
)
from gr00t.rl.robot_control.robot_collision_model import RobotCollisionModel
from gr00t.rl.robot_control.triangle_collision import TriangleCollision


SPAWN_CLEARANCE_M = (0.050, 0.050, 0.025)


@lru_cache(maxsize=4)
def robot_defaults(device):
    config = yaml.safe_load((Path(__file__).parents[1] / 'config/robot/b2z1/b2z1.yaml').read_text())
    defaults = config['robot']['init_state']['default_joint_angles']
    names = list(defaults)
    return (RobotCollisionModel(names, device),
            torch.tensor([defaults[n] for n in names], device=device, dtype=torch.float32),
            [names.index(f'joint{i}') for i in range(1, 7)], names.index('jointGripper'))


class SpawnCollision:
    """FK once per seed; reuse room BVH and lazily build relevant object BVHs."""

    def __init__(self, geometry, seeds, config):
        from gr00t.rl.pick.randomization import initial_arm_joints

        self.device = geometry.device
        self.seeds = {seed: i for i, seed in enumerate(seeds)}
        model, defaults, arm, gripper = robot_defaults(str(self.device))
        joints = defaults[None].repeat(len(seeds), 1)
        joints[:, arm] = initial_arm_joints(seeds, self.device, config)
        joints[:, gripper] = 0.
        roots = joints.new_zeros(len(seeds), 13)
        roots[:, 2], roots[:, 3] = .55, 1.
        ground = roots.new_zeros(len(seeds))
        room = BatchedSceneGeometry([geometry], torch.zeros(len(seeds), device=self.device,
                                                          dtype=torch.long), roots[:, :3]*0)
        self.checker = RobotPoseCollision(model, roots, joints, scene_collision(room, ground),
                                          ground_z=ground)
        self.assets = {}

    def corners(self, owners, poses):
        shift = torch.cat((poses[:, :2], self.checker.height[owners, None]), -1)
        return rotate_z(self.checker.corners[owners], poses[:, None, None, 2]) + shift[:, None, None]

    def room_clear(self, owners, poses):
        corners = self.corners(owners, poses)
        margin = corners.new_tensor(SPAWN_CLEARANCE_M)
        clear = self.checker.obstacles.clear(owners, corners, margin=margin).all(-1)
        lower = corners[..., 2].amin(-1)
        clear &= ~((lower < self.checker.ground_z[owners, None] - 0.005)
                   & self.checker.nonfoot).any(-1)
        return clear & torch.isfinite(poses).all(-1)

    def asset_geometry(self, asset):
        key = (asset.get('usd_path'), asset.get('_variant_seed'), asset.get('_variant_slot'),
               tuple(asset['size_m']))
        if key not in self.assets:
            if '_variant_source' in asset:
                from gr00t.rl.pick.asset_library import variant_parameters, variant_geometry
                source = asset['_variant_source']
                params = variant_parameters(source, asset['_variant_seed'], asset['_variant_slot'],
                                            placement_profile=asset.get('_variant_profile'))
                points, _ = variant_geometry(source, params)
                directory = Path(source['usd_path']).parent
            elif asset.get('usd_path'):
                directory = Path(asset['usd_path']).parent
                points = np.load(directory / 'collision_support.npy')
            else:
                directory = None
                points = np.array([[x,y,z] for x in [-.5,.5] for y in [-.5,.5]
                                   for z in [-.5,.5]], dtype=np.float32) * asset['size_m']
            low, high = np.min(points, axis=0), np.max(points, axis=0)
            self.assets[key] = dict(points=points, directory=directory,
                                   center=torch.as_tensor((low+high)/2, device=self.device, dtype=torch.float32),
                                   half=torch.as_tensor((high-low)/2, device=self.device, dtype=torch.float32),
                                   query=None)
        return self.assets[key]

    def object_clear(self, corners, asset, positions, yaw):
        data = self.asset_geometry(asset)
        # Work in the object's yaw frame, exactly as the runtime scene adapter.
        local = rotate_z(corners-positions[:, None, None], -yaw[:, None, None])
        margin = local.new_tensor(SPAWN_CLEARANCE_M)
        vectors = torch.stack((local[:, :, 4]-local[:, :, 0],
                               local[:, :, 2]-local[:, :, 0],
                               local[:, :, 1]-local[:, :, 0]), -2)
        lengths = vectors.norm(dim=-1).clamp_min(1e-8)
        axes = vectors / lengths[..., None]
        half = lengths/2 + (axes.abs()*margin).sum(-1)
        extent = (axes.abs()*half[..., None]).sum(-2)
        center = local.mean(-2)
        # Match TriangleCollision's padded OBB, including the extra world
        # extent induced by its rotated axes; raw AABB + margin is too small.
        broad = ((center + extent >= data['center']-data['half']) &
                 (center - extent <= data['center']+data['half'])).all(-1)
        result = torch.ones(len(corners), device=self.device, dtype=torch.bool)
        owner, part = torch.where(broad)
        if len(owner):
            if data['query'] is None:
                if data['directory'] is not None:
                    faces = np.load(data['directory'] / 'collision_faces.npy')
                else:
                    faces = np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],
                                      [2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
                data['query'] = TriangleCollision(data['points'], self.device, indices=faces)
            clear = data['query'].clear(local[owner, part], margin=margin)
            result[owner[~clear]] = False
        return result

    def filter_candidates(self, candidates, assets, *, include_target=True):
        valid = torch.stack([row['checks']['valid'] for row in candidates])
        passed = torch.zeros_like(valid)
        owners, columns = torch.where(valid)
        poses = torch.stack([torch.cat((row['base_xy'], row['base_yaw'][:, None]), -1)
                             for row in candidates])
        room = torch.zeros(len(owners), device=self.device, dtype=torch.bool)
        for begin in range(0, len(owners), 128):
            end = begin+128
            room[begin:end] = self.room_clear(owners[begin:end],
                                                  poses[owners[begin:end], columns[begin:end]])
        if not include_target:
            passed[owners, columns] = room
        for seed_row, asset in enumerate(assets if include_target else ()):
            active = torch.where(room & (owners == seed_row))[0]
            for batch in active.split(128):
                if not len(batch):continue
                own, col = owners[batch], columns[batch]
                corners = self.corners(own, poses[own, col])
                row = candidates[seed_row]
                passed[own, col] = self.object_clear(corners, asset, row['object_position'][col],
                                                    row['object_yaw'][col])
        for i, row in enumerate(candidates):
            row['checks']['spawn_whole_robot_clear'] = passed[i]
            row['checks']['valid'] &= passed[i]

    def filter_distractors(self, episodes, assets, asset_ids, positions, yaw, valid):
        """Reject colliding object proposals before the existing slot selection."""
        owners, columns = torch.where(valid)
        if not len(owners):return valid
        source = torch.tensor([self.seeds[e['seed']] for e in episodes], device=self.device)
        poses = positions.new_tensor([[*e['base_xy'], e['base_yaw']] for e in episodes])
        corners = self.corners(source, poses)
        result = valid.clone()
        for row, choices in enumerate(assets):
            for index, asset in enumerate(choices):
                active = torch.where((owners == row) & (asset_ids[owners, columns] == index))[0]
                for batch in active.split(128):
                    if not len(batch):continue
                    own, col = owners[batch], columns[batch]
                    result[own, col] = self.object_clear(corners[own], asset, positions[own, col],
                                                         yaw[own, col])
        return result
