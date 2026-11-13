"""Doorman locomotion in unrotated VLNVerse rooms with connected-side resets."""
import torch
import isaaclab.sim as sim_utils
from legged_gym.envs.manip_loco.manip_loco import ManipLocoIsaacLab

from gr00t.rl.vlnverse_doors.catalog import CollisionGrid
from gr00t.rl.vlnverse_doors.runtime import robot_side


class VlnverseDoorEnvironment(ManipLocoIsaacLab):
    copy_environment_source=True

    def _apply_action(self):
        super()._apply_action()
        if not hasattr(self,'_native_latch_groups'):
            from .native_latch import NativeLatch,NativeLatchCfg
            self._native_latch_groups=[]
            for asset,env_ids in zip(self.door.assets,self.door.group_env_ids):
                native=[bool(self.vlnverse_doorways[i].get('native_geometry_binding')) for i in env_ids.detach().cpu().tolist()]
                if not any(native):continue
                if not all(native):raise RuntimeError('Native latch groups must have homogeneous bindings')
                # The existing Doorman hinge drive already supplies passive
                # resistance. Add only the bolt's locking relationship here.
                latch=NativeLatch(NativeLatchCfg(unlocked_damping_nm_s_per_rad=0.))
                self._native_latch_groups.append((asset,latch,asset.joint_names.index('hinge_joint'),asset.joint_names.index('handle_joint')))
        for asset,latch,hinge,handle in self._native_latch_groups:
            state=latch.step(asset.data.joint_pos[:,hinge],asset.data.joint_vel[:,hinge],asset.data.joint_pos[:,handle])
            effort=torch.zeros_like(asset.data.joint_pos)
            effort[:,hinge]=state['hinge_effort_nm']
            asset.set_joint_effort_target(effort)

    def _prepare_task_scene(self):
        self.vlnverse_doorways=self.cfg.vlnverse_doorways
        self.vlnverse_robot_sides=[robot_side(r,self.cfg.vlnverse_door_motion) for r in self.vlnverse_doorways]
        grids = {}
        self.vlnverse_grids = []
        for record in self.vlnverse_doorways:
            path = record.get('body_only_collision_grid', record['collision_grid'])
            if path not in grids:
                grids[path] = CollisionGrid.load(path)
            self.vlnverse_grids.append(grids[path])

    def _install_room_scene(self):
        from gr00t.rl.simulator.isaacsim.scene_assembly import SceneAssembly

        self.scene_assembly = SceneAssembly(
            [(f'/World/envs/env_{i}/VlnverseScene',
              r.get('collision_scene_usd', r['source_usd']))
             for i, r in enumerate(self.vlnverse_doorways)],
            provider='vlnverse',
        )
        self.scene_assembly.initialize(
            sim_utils, self.scene, self.cfg.terrain.prim_path,
            replaced_prims=[(record['source_prim'].removeprefix('/Root'),)
                            for record in self.vlnverse_doorways],
            explicit_renderables=bool(self._rgb_camera_rigs),
        )

    def _setup_scene(self):
        # Rooms never participate in robot/task-asset cloning in either task.
        super()._setup_scene()
        self._install_room_scene()
        from gr00t.rl.vlnverse_doors.scene_queries import RoomClearance
        self.vlnverse_clearance=RoomClearance(self.vlnverse_doorways,self.scene.env_origins,self.device)

    def close(self):
        assembly = getattr(self, "scene_assembly", None)
        if assembly is not None:
            assembly.close()
        super().close()

    # Native CAD uses its intrinsic joints and ordinary scene contacts. The old
    # generated-handle AABB sweep must not rewrite limits or reject native doors.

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
        )
