"""Imported-scene lifecycle, composed independently of robot task controllers."""
from gr00t.rl.startup_timing import startup_phase, get_startup_timing, timed_call

import os
import resource
import time
from pathlib import Path

from .scene_assets import SCENE_PROVIDERS, resolve_scene_asset
from .scene_physics import disable_embedded_physics_scenes


class SceneAssembly:
    """Resolve/spawn a provider's rooms, then finalize after task assets exist.

    Tasks own their objects and reset/control rules. The scene owns compiled
    mechanisms and their physics; this layer never imports a task.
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
        self._static_room_replication = None
        self._resolved_assets = ()
        self.initialization_trace = []
        self._door_physics = None
        self.brightness = []

    def bind_door_articulations(self, assets, *, stage=None, physics_type=None):
        """Reuse existing SDK views; scene physics must not duplicate task views."""
        if not self.spawned:
            raise RuntimeError('Load scene assets before binding mechanism physics')
        if self._door_physics is not None:
            raise RuntimeError('Door scene physics is already bound')
        from gr00t.rl.scene.door_physics import DoorPhysics

        parameters = None
        if stage is not None:
            import json
            from gr00t.rl.scene.mechanism_assets import PHYSICS_VARIANT
            parameters = {}
            for root, _ in self.roots:
                for relative in stage.GetPrimAtPath(root).GetCustomDataByKey('scene_mechanism_paths') or ():
                    prim = stage.GetPrimAtPath(root + relative)
                    if prim.GetVariantSet(PHYSICS_VARIANT).GetVariantSelection() == 'dynamic':
                        parameters[root + relative] = json.loads(prim.GetCustomDataByKey('scene_passive_physics'))
        self._door_physics = (physics_type or DoorPhysics)(assets, parameters)

    def apply_physics(self):
        if self._door_physics is not None:
            self._door_physics.step()

    def door_latch_locked(self, group_env_ids, num_envs):
        """Read the applied mechanism lock state without changing physics."""
        if self._door_physics is None:
            return None
        return self._door_physics.locked_state(group_env_ids, num_envs)

    @startup_phase('scene.assembly')
    def initialize(self, sim_utils, scene, terrain_prim_path, *,
                   replaced_prims=None, install_task_assets=None,
                   explicit_renderables=False, dynamic_mechanisms=None, episode_seeds=None,
                   brightness_records=None):
        """The task-independent room lifecycle used by all manipulation tasks.

        Replacement paths are relative to each room root. They are also the
        physics reuse key, so tasks cannot forget to distinguish room variants.
        The optional callback installs task objects before collision filtering
        and final light membership are resolved.
        """
        if self.spawned:
            raise RuntimeError("Scene assembly was already spawned")
        replacements = (((),) * len(self.roots) if replaced_prims is None else
                        tuple(tuple(paths) for paths in replaced_prims))
        if len(replacements) != len(self.roots):
            raise ValueError("Room replacements must match environment count")
        selections = (((),) * len(self.roots) if dynamic_mechanisms is None else
                      tuple((row,) if isinstance(row, str) else tuple(row) for row in dynamic_mechanisms))
        if len(selections) != len(self.roots):
            raise ValueError('Mechanism selections must match environment count')
        if any(len(set(row)) != len(row) for row in selections):
            raise ValueError('Mechanism selections must be unique')
        seeds = (None,) * len(self.roots) if episode_seeds is None else tuple(episode_seeds)
        if len(seeds) != len(self.roots):
            raise ValueError('Episode seeds must match scene count')
        for paths in (*replacements, *selections):
            if any(not path.startswith("/") or ".." in path.split("/") for path in paths):
                raise ValueError("Replacement paths must be relative to the room root")
        started = time.perf_counter()
        def record(phase):
            get_startup_timing().mark("scene_checkpoint",phase=phase,elapsed_s_in_assembly=time.perf_counter()-started)
            resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
            self.initialization_trace.append({
                "phase": phase,
                "elapsed_s": time.perf_counter() - started,
                "rss_bytes": resident_pages * os.sysconf("SC_PAGE_SIZE"),
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            })
        record("begin")
        try:
            self._spawn(sim_utils)
            record("scene_assets")
            stage = sim_utils.get_current_stage()
            for (root, _), paths in zip(self.roots, replacements, strict=True):
                for relative in paths:
                    prim = stage.GetPrimAtPath(root + relative)
                    if not prim:
                        raise RuntimeError("Missing replaced scene asset: " + root + relative)
                    prim.SetActive(False)
            record("source_replacements")
            if dynamic_mechanisms is not None:
                from gr00t.rl.scene.mechanism_assets import activate_scene_mechanisms
                for (root, _), row, seed in zip(self.roots, selections, seeds, strict=True):
                    activate_scene_mechanisms(stage, root, row, episode_seed=seed)
                record('mechanism_physics')
            if install_task_assets is not None:
                timed_call('scene.install_task_assets', install_task_assets)
            record("task_assets")
            from .scene_physics import disable_zero_area_triangle_colliders, normalize_mirrored_cube_colliders, normalize_static_sdf_colliders
            cube_repairs = timed_call('scene.normalize_mirrored_colliders', normalize_mirrored_cube_colliders, stage, self.roots)
            static_sdf_repairs = timed_call('scene.normalize_sdf_colliders', normalize_static_sdf_colliders, stage, self.roots)
            zero_area_colliders = timed_call('scene.disable_degenerate_colliders', disable_zero_area_triangle_colliders, stage, self.roots)
            if zero_area_colliders:
                print(f"[scene][zero-area-colliders] removed={len(zero_area_colliders)}", flush=True)
            timed_call('scene.filter_collisions',scene.filter_collisions,global_prim_paths=[terrain_prim_path])
            record("collision_filter")
            variants = tuple(paths + (('dynamic_mechanisms', tuple(sorted(row))),)
                             if dynamic_mechanisms is not None else paths
                             for paths, row in zip(replacements, selections, strict=True))
            self._enable_static_replication(stage, variants=variants)
            record("physics_reuse")
            self._finalize_rendering(stage, terrain_prim_path,
                                    explicit_renderables=explicit_renderables)
            if episode_seeds is not None:
                from .scene_brightness import randomize_scene_brightness

                self.brightness = randomize_scene_brightness(
                    stage, self.roots, seeds, recorded=brightness_records)
            record("scene_rendering")
            groups = [] if self._static_room_replication is None else self._static_room_replication.groups
            copies = sum(len(targets) for _, targets in groups)
            self.initialization_summary = {
                "provider": self.provider,
                "rooms": len(self.roots),
                "unique_room_assets": len(set(self._resolved_assets)),
                "source_replacements": sum(map(len, replacements)),
                "selected_scene_mechanisms": sum(map(len, selections)),
                "mirrored_cube_corrections": len(cube_repairs),
                "static_sdf_triangle_colliders": len(static_sdf_repairs),
                "zero_area_triangle_colliders_disabled": len(zero_area_colliders),
                "nested_background_body_corrections": len(self.normalized_background_bodies),
                "physics_sources": getattr(self._static_room_replication, "parsed_source_units", len(self.roots) - copies),
                "physics_partition_units": getattr(self._static_room_replication, "total_units", len(self.roots)),
                "physics_unit_type": "static_subtree",
                "physics_copies": copies,
                "reused_source_groups": len(groups),
            }
            get_startup_timing().mark('scene_summary',**self.initialization_summary)
        except BaseException:
            self.close()
            raise

    @startup_phase('scene.spawn_usd')
    def _spawn(self, sim_utils):
        if self.spawned:
            raise RuntimeError("Scene assembly was already spawned")
        paths = [str(resolve_scene_asset(asset, provider=self.provider)) for _, asset in self.roots]
        # Spawn each distinct asset at its first real environment path. The SDK
        # MultiUsdFileCfg builds one temporary room per row, then deletes that
        # entire template subtree; Fabric processes that deletion synchronously.
        # Copy only authored reference specs, as the SDK does, without templates.
        from pxr import Sdf

        stage = sim_utils.get_current_stage()
        sources, copies = {}, []
        for (root, _), asset in zip(self.roots, paths):
            if asset not in sources:
                config = sim_utils.UsdFileCfg(usd_path=asset)
                with get_startup_timing().phase('scene.usd_reference',asset=asset,root=root):
                    config.func(root, config)
                sources[asset] = root
            else:
                copies.append((sources[asset], root))
        layer = stage.GetRootLayer()
        with Sdf.ChangeBlock():
            for source, target in copies:
                Sdf.CreatePrimInLayer(layer, Sdf.Path(target).GetParentPath())
                if not Sdf.CopySpec(layer, source, layer, target):
                    raise RuntimeError("Could not copy scene asset reference: " + target)
        self.disabled_physics_scenes = disable_embedded_physics_scenes(stage, self.roots)
        from .scene_physics import normalize_nested_kinematic_bodies
        self.normalized_background_bodies = normalize_nested_kinematic_bodies(stage, self.roots)
        self._resolved_assets = tuple(paths)
        self.spawned = True

    @startup_phase('scene.register_physics_replication')
    def _enable_static_replication(self, stage, *, variants=None):
        """Share unchanged VLNVerse subtrees, retaining every local variant.

        Variant keys identify replacements and scene overlays. Changed subtrees
        stay separate; task mechanisms outside room roots are never replicated.
        """
        if not self.spawned:
            raise RuntimeError("Spawn scenes before registering static replication")
        if self.provider not in ("vlnverse", "manual"):
            return None
        if self._static_room_replication is not None:
            raise RuntimeError("Static room replication was already registered")
        from .scene_replication import register_static_room_replication

        variants = (None,) * len(self.roots) if variants is None else tuple(variants)
        if len(variants) != len(self.roots):
            raise ValueError("Room physics variants must match environment count")
        roots = [(root, (asset, variant)) for (root, _), asset, variant in
                 zip(self.roots, self._resolved_assets, variants, strict=True)]
        self._static_room_replication = register_static_room_replication(stage, roots)
        groups = [] if self._static_room_replication is None else self._static_room_replication.groups
        copies = sum(len(targets) for _, targets in groups)
        sources = getattr(self._static_room_replication, "parsed_source_units", len(roots) - copies)
        print(f"[scene][physics-reuse] source_subtrees={sources} "
              f"replicated_subtrees={copies} rooms={len(roots)}", flush=True)
        return self._static_room_replication

    def close(self):
        self._door_physics = None
        if self._static_room_replication is not None:
            self._static_room_replication.close()
            self._static_room_replication = None

    @startup_phase('scene.finalize_rendering')
    def _finalize_rendering(self, stage, terrain_prim_path, *, explicit_renderables=False):
        if not self.spawned:
            raise RuntimeError("Spawn scenes before finalizing their rendering")
        if self.provider in ("vlnverse", "manual"):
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
