"""Doorman locomotion in unrotated VLNVerse rooms with connected-side resets."""
from gr00t.rl.startup_timing import startup_phase
import json

import isaaclab.sim as sim_utils
from legged_gym.envs.manip_loco.manip_loco import ManipLocoIsaacLab

from gr00t.rl.vlnverse_doors.runtime import robot_side
from gr00t.rl.vlnverse_doors.room_geometry import load_room_grid


class VlnverseDoorEnvironment(ManipLocoIsaacLab):
    copy_environment_source=True

    def get_control_state(self):
        state = super().get_control_state()
        state['door_latch_locked'] = self.scene_assembly.door_latch_locked(
            self.door.group_env_ids, self.num_envs)
        return state

    @startup_phase('vlnverse.prepare_room_grids')
    def _prepare_task_scene(self):
        self.vlnverse_doorways=self.cfg.vlnverse_doorways
        self.vlnverse_robot_sides=[robot_side(r,self.cfg.vlnverse_door_motion) for r in self.vlnverse_doorways]
        grids = {}
        self.vlnverse_grids = []
        from gr00t.rl.vlnverse_doors.runtime import scene_door_exclusions
        for record in self.vlnverse_doorways:
            key = (record.get('collision_scene_usd', record['source_usd']),
                   scene_door_exclusions(record), float(record['center'][2]),
                   float(record.get('resolution_m', .02)))
            if key not in grids:
                grids[key] = load_room_grid(record)
            self.vlnverse_grids.append(grids[key])

    @startup_phase('vlnverse.install_rooms_and_doors')
    def _install_room_scene(self):
        from gr00t.rl.simulator.isaacsim.scene_assembly import SceneAssembly

        self.scene_assembly = SceneAssembly(
            [(f'/World/envs/env_{i}/VlnverseScene',
              r.get('scene_usd_path', r.get('collision_scene_usd', r['source_usd'])))
             for i, r in enumerate(self.vlnverse_doorways)],
            provider='vlnverse',
        )
        compiled = getattr(self.cfg, 'scene_mechanism_targets', None) is not None
        self.scene_assembly.initialize(
            sim_utils, self.scene, self.cfg.terrain.prim_path,
            replaced_prims=[tuple(path.removeprefix('/Root') for path in (
                ([] if compiled else [record['source_prim']])
                + record.get('runtime_removed_prims', []))) for record in self.vlnverse_doorways],
            dynamic_mechanisms=([[record['scene_mechanism_path']] for record in self.vlnverse_doorways]
                                if compiled else None),
            episode_seeds=self.cfg.vlnverse_episode_seeds,
            brightness_records=getattr(self.cfg, 'scene_brightness_records', None),
            install_task_assets=self._attach_existing_doors if compiled else None,
            explicit_renderables=bool(self._rgb_camera_rigs),
        )
        from gr00t.rl.vlnverse_doors.physics import VlnverseDoorPhysics
        self.scene_assembly.bind_door_articulations(self.door.assets,
            stage=sim_utils.get_current_stage() if compiled else None,
            physics_type=VlnverseDoorPhysics)

    def _bind_existing_scene_articulations(self):
        self._install_room_scene()

    @startup_phase('vlnverse.attach_compiled_doors')
    def _attach_existing_doors(self):
        from isaaclab.assets import Articulation
        from legged_gym.envs.manip_loco.grouped_articulation import GroupedArticulation
        from gr00t.rl.envs.door.reset_sampling import pack_door_reset_obstacles

        stage = sim_utils.get_current_stage()
        snapshots = self.cfg.scene_mechanism_snapshots
        if snapshots is not None:
            from gr00t.rl.simulator.isaacsim.asset_snapshot_restore import restore_asset_snapshot
            for path, snapshot in zip(self.cfg.scene_mechanism_targets, snapshots, strict=True):
                restore_asset_snapshot(stage, path, snapshot)
        self._prepare_existing_door_articulations(stage)
        assets, groups = [], []
        for config, rows in self.cfg.doorman_door_groups:
            if config.spawn is not None:
                raise ValueError('Compiled scene doors must not use a geometry spawner')
            assets.append(Articulation(config))
            groups.append(rows)
        self.door = GroupedArticulation(assets, groups, self.num_envs,
            initial_root_states=self.cfg.doorman_initial_root_states,
            entity_paths=self.cfg.scene_mechanism_targets)
        self.scene.articulations['door'] = self.door
        cache, obstacles = {}, []
        for path, record in zip(self.cfg.scene_mechanism_targets, self.vlnverse_doorways, strict=True):
            key = (record['scene_usd_path'], record['scene_mechanism_path'])
            if key not in cache:
                prim = stage.GetPrimAtPath(path)
                cache[key] = (json.loads(prim.GetCustomDataByKey('scene_reset_obstacles')),
                              float(prim.GetCustomDataByKey('doorWidth')))
            obstacles.append(cache[key])
        self._door_reset_obstacles, self._door_reset_widths = pack_door_reset_obstacles(obstacles, self.device)

    def _prepare_existing_door_articulations(self, stage):
        """Provider-specific live physics normalization, after snapshot restore."""

    def _setup_scene(self):
        # Rooms never participate in robot/task-asset cloning in either task.
        super()._setup_scene()
        if getattr(self.cfg, 'scene_mechanism_targets', None) is None:
            self._install_room_scene()
        from gr00t.rl.vlnverse_doors.scene_queries import RoomClearance
        self.vlnverse_clearance=RoomClearance(self.vlnverse_doorways,self.scene.env_origins,self.device)

    def close(self):
        assembly = getattr(self, "scene_assembly", None)
        if assembly is not None:
            assembly.close()
        super().close()

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        assembly = getattr(self, 'scene_assembly', None)
        physics = getattr(assembly, '_door_physics', None)
        if physics is not None:
            physics.reset(self.door.group_env_ids, env_ids)

    # Native CAD uses its intrinsic joint limits and ordinary scene contacts.

    def _sample_room_door_reset(self,env_ids,seeds,joint_positions,geometry):
        from .reset_sampling import sample_grouped_room_resets

        room_by_row={row:scene for scene,owners in self.vlnverse_clearance._room_geometries()
                     for row in owners}
        rows = env_ids.detach().cpu().tolist()
        return sample_grouped_room_resets(
            seeds, joint_positions, geometry,
            tuple(value[env_ids] for value in self._door_reset_obstacles),
            self._door_reset_widths[env_ids],
            [1. if self.vlnverse_robot_sides[row] == 'positive_x' else -1. for row in rows],
            self.cfg.doorman_front_camera_offset_xy, float(self.cfg.doorman_robot_init_height),
            [self.vlnverse_doorways[row] for row in rows],
            [self.vlnverse_grids[row] for row in rows], [room_by_row[row] for row in rows],
            rejected=(self._doorman_rejected_reset_poses[env_ids]
                      if hasattr(self,'_doorman_rejected_reset_poses') else None),
            rejected_valid=(self._doorman_rejected_reset_valid[env_ids]
                            if hasattr(self,'_doorman_rejected_reset_valid') else None),
        )
