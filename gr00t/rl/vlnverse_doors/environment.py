"""Doorman locomotion in unrotated VLNVerse rooms with connected-side resets."""
import math
import numpy as np
import torch
import isaaclab.sim as sim_utils
from legged_gym.envs.manip_loco.manip_loco import ManipLocoIsaacLab
from pxr import Usd,UsdGeom,UsdPhysics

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

    def _setup_imported_scene(self):
        self.vlnverse_doorways=self.cfg.vlnverse_doorways
        self.vlnverse_robot_sides=[robot_side(r,self.cfg.vlnverse_door_motion) for r in self.vlnverse_doorways]
        self.vlnverse_grids=[CollisionGrid.load(r.get('body_only_collision_grid',r['collision_grid'])) for r in self.vlnverse_doorways]
        from gr00t.rl.simulator.isaacsim.vlnverse_corrections import scope_scene_lights
        from gr00t.rl.vlnverse_doors.scene_assets import door_scene_path
        scenes=sim_utils.MultiUsdFileCfg(usd_path=[str(door_scene_path(r.get('collision_scene_usd',r['source_usd'])))
            for r in self.vlnverse_doorways],random_choice=False)
        scenes.func('/World/envs/env_.*/VlnverseScene',scenes)
        stage=sim_utils.get_current_stage()
        for row,r in enumerate(self.vlnverse_doorways):
            prefix=f'/World/envs/env_{row}/VlnverseScene'
            target=prefix+r['source_prim'].removeprefix('/Root')
            if not stage.GetPrimAtPath(target): raise RuntimeError('Missing original door assembly: '+target)
            stage.GetPrimAtPath(target).SetActive(False)
            for p in Usd.PrimRange(stage.GetPrimAtPath(prefix)):
                if p.IsA(UsdPhysics.Scene): p.SetActive(False)
                elif p.HasAPI(UsdPhysics.RigidBodyAPI): UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
        scope_scene_lights(stage,[(f'/World/envs/env_{i}/VlnverseScene',r['source_usd']) for i,r in enumerate(self.vlnverse_doorways)])

    def _setup_scene(self):
        # IsaacLab's clone-from-env0 can replace per-environment native door
        # subtrees (including applied physics schemas), and scene references.
        # Preserve complete USD specs instead of reconstructing attributes only.
        from gr00t.rl.vlnverse_doors.room_geometry import clone_preserving_asset_specs
        native_clone=self.scene.clone_environments
        def clone_preserving_room_assets(*args,**kwargs):
            paths=[]
            for row,record in enumerate(self.cfg.vlnverse_doorways):
                prefix=f'/World/envs/env_{row}'
                paths.extend((prefix+'/VlnverseScene',prefix+f"/door_{record['hinge_side']}"))
            return clone_preserving_asset_specs(sim_utils.get_current_stage(),paths,
                                               lambda:native_clone(*args,**kwargs))
        self.scene.clone_environments=clone_preserving_room_assets
        try:
            super()._setup_scene()
        finally:
            self.scene.clone_environments=native_clone
        from gr00t.rl.vlnverse_doors.scene_queries import RoomClearance
        self.vlnverse_clearance=RoomClearance(self.vlnverse_doorways,self.scene.env_origins,self.device)

    # Native CAD uses its intrinsic joints and ordinary scene contacts. The old
    # generated-handle AABB sweep must not rewrite limits or reject native doors.

    def _sample_room_door_reset(self,env_ids,seeds,joint_positions,geometry):
        from .reset_sampling import sample_room_reset

        room_by_row={row:scene for scene,owners in self.vlnverse_clearance._room_geometries()
                     for row in owners}
        poses=[]
        for j,row in enumerate(env_ids.detach().cpu().tolist()):
            record=self.vlnverse_doorways[row]
            side=1. if self.vlnverse_robot_sides[row]=='positive_x' else -1.
            pose=sample_room_reset(
                seeds[j:j+1],joint_positions[j:j+1],geometry,
                tuple(value[row:row+1] for value in self._door_reset_obstacles),
                self._door_reset_widths[row:row+1],side,
                self.cfg.doorman_front_camera_offset_xy,
                float(self.cfg.doorman_robot_init_height),
                center=record['center'],door_yaw=record['yaw_rad'],
                grid=self.vlnverse_grids[row],room=room_by_row[row],
            )
            poses.append(pose[0])
        return torch.stack(poses)
