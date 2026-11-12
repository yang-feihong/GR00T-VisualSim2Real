"""Imported-scene lifecycle, composed independently of robot task controllers."""

from .scene_assets import SCENE_PROVIDERS, resolve_scene_asset
from .scene_physics import disable_embedded_physics_scenes


class SceneAssembly:
    """Resolve/spawn a provider's rooms, then finalize after task assets exist.

    Tasks own their objects, door mechanisms and reset/control rules. They pass
    only scene roots and asset paths here; this layer never imports a task.
    """

    def __init__(self, scene_roots, *, provider):
        if provider not in SCENE_PROVIDERS:
            raise ValueError(f"Unsupported scene provider: {provider}")
        self.provider = provider
        self.roots = tuple((str(root), str(asset)) for root, asset in scene_roots)
        if not self.roots or len({root for root, _ in self.roots}) != len(self.roots):
            raise ValueError("Scene assembly requires nonempty, unique scene roots")
        self.spawned = False
        self.disabled_physics_scenes = 0

    def spawn(self, sim_utils):
        if self.spawned:
            raise RuntimeError("Scene assembly was already spawned")
        paths = [str(resolve_scene_asset(asset, provider=self.provider)) for _, asset in self.roots]
        # Keep the SDK's batched spawner and its scene/seed order.
        parents = [root.rsplit("/", 1)[0] for root, _ in self.roots]
        names = {root.rsplit("/", 1)[1] for root, _ in self.roots}
        if len(names) != 1 or parents != [f"/World/envs/env_{i}" for i in range(len(parents))]:
            raise ValueError("Scene roots must share a name in consecutive environment rows")
        config = sim_utils.MultiUsdFileCfg(usd_path=paths, random_choice=False)
        config.func(f"/World/envs/env_.*/{next(iter(names))}", config)
        stage = sim_utils.get_current_stage()
        self.disabled_physics_scenes = disable_embedded_physics_scenes(stage, self.roots)
        self.spawned = True

    def finalize_rendering(self, stage, terrain_prim_path, *, explicit_renderables=False):
        if not self.spawned:
            raise RuntimeError("Spawn scenes before finalizing their rendering")
        if self.provider == "vlnverse":
            from .scene_rendering import configure_vlnverse_scene_rendering

            configure_vlnverse_scene_rendering(
                stage, terrain_prim_path, self.roots,
                explicit_renderables=explicit_renderables,
            )
        else:
            # Doorman's floor and lighting differ from native-room defaults.
            # Scope source lights while preserving its auxiliary terrain.
            from .scene_lighting import scope_scene_lights
            from .scene_rendering import disable_task_camera_lights

            disable_task_camera_lights(stage)
            scope_scene_lights(stage, self.roots, explicit_renderables=explicit_renderables)
