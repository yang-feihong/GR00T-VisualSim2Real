"""Native Door232 in its complete scene, using the shared room/reset lifecycle."""
import isaaclab.sim as sim_utils
from gr00t.rl.vlnverse_doors.environment import VlnverseDoorEnvironment


class ManualDoorEnvironment(VlnverseDoorEnvironment):
    def _prepare_existing_door_articulations(self, stage):
        from .articulation import configure_fixed_base
        for target in self.cfg.scene_mechanism_targets:
            configure_fixed_base(stage, target)

    def _reset_idx(self, env_ids):
        if not getattr(self, '_manual_fixed_base_verified', False):
            if any(not asset.is_fixed_base for asset in self.door.assets):
                raise RuntimeError('Manual Door232 was not initialized as a fixed-base articulation')
            self._manual_fixed_base_verified = True
        super()._reset_idx(env_ids)

    def _configure_canonical_doorman_env_origins(self):
        # The native scene needs 250 m spacing. The seed lattice used by the
        # small door fixtures would put it kilometres from zero and lose the
        # sub-millimetre precision required by PhysX resting contacts. Keep a
        # compact pool of scene slots; replay translates the recorded origins.
        from gr00t.rl.manual_doors.runtime import scene_slot_origins
        from gr00t.rl.task_runtime import place_environment_origins
        origins = scene_slot_origins(self.num_envs, self.scene.cfg.env_spacing,
                                     device=self.device)
        place_environment_origins(self.scene, origins)
        self._canonical_doorman_env_origins = origins

    def _install_room_scene(self):
        from gr00t.rl.simulator.isaacsim.scene_assembly import SceneAssembly
        self.scene_assembly = SceneAssembly(
            [(f'/World/envs/env_{i}/ManualScene',r['scene_usd_path'])
             for i,r in enumerate(self.vlnverse_doorways)],provider='manual')
        self.scene_assembly.initialize(sim_utils,self.scene,self.cfg.terrain.prim_path,
            install_task_assets=self._attach_existing_doors,
            episode_seeds=self.cfg.vlnverse_episode_seeds,
            # This large scene has hundreds of lights. Ancestor links cause
            # Hydra/Fabric to repeatedly expand the entire scene even when
            # no cameras were requested; exact geometry membership is equal.
            explicit_renderables=True,
            brightness_records=getattr(self.cfg,'scene_brightness_records',None))
        from gr00t.rl.vlnverse_doors.physics import VlnverseDoorPhysics
        self.scene_assembly.bind_door_articulations(self.door.assets,
            physics_type=VlnverseDoorPhysics)


    def _attach_existing_doors(self):
        from pxr import Gf, UsdPhysics
        if self.cfg.scene_mechanism_snapshots is None:
            from .physics import author_episode_dynamics
            stage = sim_utils.get_current_stage()
            for target, seed in zip(self.cfg.scene_mechanism_targets,
                                     self.cfg.vlnverse_episode_seeds, strict=True):
                author_episode_dynamics(stage, target, seed)
        super()._attach_existing_doors()
        stage = sim_utils.get_current_stage()
        origins = self.scene.env_origins.detach().cpu().tolist()
        for target, record, origin in zip(self.cfg.scene_mechanism_targets,
                                          self.vlnverse_doorways, origins, strict=True):
            # A world-fixed joint has no body0 whose transform would inherit
            # the parallel environment placement. Move that anchor explicitly.
            fixed = UsdPhysics.FixedJoint(stage.GetPrimAtPath(target + '/source_frame/fixed_joint'))
            fixed.GetLocalPos0Attr().Set(Gf.Vec3f(*[a+b for a,b in zip(record['center'], origin)]))
