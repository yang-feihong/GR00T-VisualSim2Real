"""Exercise the real door environment with an explicitly unpublished asset bank."""
import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path


def wall_query_probes(asset):
    """Choose non-coplanar source landmarks, independently of the terrain plane."""
    import numpy as np
    from pxr import Usd, UsdGeom
    from gr00t.rl.simulator.isaacsim.collision_mesh import enabled_collision_meshes, indexed_world_mesh

    stage = Usd.Stage.Open(str(asset))
    transforms = UsdGeom.XformCache()
    for prim in enabled_collision_meshes(stage, omit_ground_paths=True):
        if '/wall/' not in str(prim.GetPath()).lower() and '/wall_' not in str(prim.GetPath()).lower():
            continue
        points, faces = indexed_world_mesh(prim, transforms)
        triangles = points[faces[:512]]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        length = np.linalg.norm(normals, axis=-1)
        valid = (length > .01) & (abs(normals[:, 2]) < .1 * length)
        indices = np.flatnonzero(valid)
        if len(indices):
            indices = indices[np.argsort(length[indices])[-3:]]
            return [(triangles[i].mean(0), normals[i] / length[i]) for i in indices]
    raise ValueError('No non-coplanar wall-query landmark in asset: ' + str(asset))


def main():
    from gr00t.rl.apps.manipulation_cli import _parser, _default_paths
    from legged_gym.utils.isaaclab_app import launch_app
    parser = _parser()
    parser.add_argument('--compiled-bank', required=True, type=Path)
    parser.add_argument('--validation-scene', default='kujiale_0120')
    parser.add_argument('--validation-scenes', nargs='+')
    parser.add_argument('--validation-count', type=int, default=4)
    parser.add_argument('--query-api-only', action='store_true')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads((args.compiled_bank / 'runtime_doorways.json').read_text())
    if not data.get('diagnostic_only') or data.get('published') is not False:
        raise ValueError('This probe requires an explicitly unpublished staged bank')
    chosen = []
    if args.validation_scenes:
        if args.validation_count != 20 * len(args.validation_scenes):
            raise ValueError('Capacity probe uses exactly 20 episodes per selected scene')
        for scene_id in args.validation_scenes:
            members = [row for row in data['doorways'] if row['scene_id'] == scene_id]
            if not members:
                raise ValueError('No staged mechanisms in scene: ' + scene_id)
            chosen.extend(members[row % len(members)] for row in range(20))
    else:
        if args.validation_count != 4:
            raise ValueError('Four-environment binding probe requires --validation-count 4')
        records = [row for row in data['doorways'] if row['scene_id'] == args.validation_scene]
        for side in ('left', 'right'):
            members = [row for row in records if row['hinge_side'] == side]
            if len(members) < 2:
                raise ValueError('Probe scene must have two doors of each hinge side')
            chosen.extend(members[:2])
    chosen = [copy.deepcopy(record) for record in chosen]
    args.num_envs = len(chosen)
    args.batched_envs = len(chosen)
    args.episode_seeds = list(range(1700, 1700 + len(chosen)))
    args.seed = args.episode_seeds[0]
    args.door_scene = 'vlnverse'
    args.door_motion = 'push'
    args.vlnverse_source_doorways = chosen
    args.doorman_randomize_robot_init = False
    args.record_video = False
    args.rgb_camera_config = None
    args.xr_publish_rgb_camera = False
    args.kit_args = ((getattr(args, 'kit_args', '') or '')
        + ' --/UJITSO/datastore/allowLocalDataStore=false'
        + ' --/persistent/physics/useLocalMeshCache=false').strip()
    _default_paths(args)
    app = launch_app(args)
    started = time.perf_counter()
    try:
        if args.query_api_only:
            import isaaclab.sim as sim_utils
            import omni.physx
            sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=args.device, enable_scene_query_support=True))
            box = sim_utils.CuboidCfg(size=(.2, 1., 1.), collision_props=sim_utils.CollisionPropertiesCfg())
            box.func('/World/QueryBox', box)
            sim.reset()
            sim.step(render=False)
            hits = []
            def on_hit(hit):
                hits.append(str(hit.collision))
                return True
            any_hit = omni.physx.get_physx_scene_query_interface().raycast_all((1., 0., 0.), (-1., 0., 0.), 2., on_hit)
            assert any(path.startswith('/World/QueryBox') for path in hits), hits
            (args.output_dir / 'report.json').write_text(json.dumps(dict(status='passed', any_hit=bool(any_hit), hit_count=len(hits), hits=hits)) + '\n')
            print('RAYCAST_ALL_API_PASSED', any_hit, hits, flush=True)
            os._exit(0)
        import torch
        from gr00t.rl.auto_open.environment import create_door_environment
        from pxr import UsdPhysics
        def configure(cfg):
            cfg.sim.enable_scene_query_support = True
        env, cfg = create_door_environment(args, configure)
        initialization_s = time.perf_counter() - started
        targets = cfg.scene_mechanism_targets
        assert all(group.spawn is None for group, _ in cfg.doorman_door_groups)
        assert len(env.door.root_physx_view.prim_paths) == len(chosen)
        for row, target in enumerate(targets):
            assert env.door.prim_path_for_env(row) == target
            for side in ('left', 'right'):
                assert not env.sim.stage.GetPrimAtPath(f'/World/envs/env_{row}/door_{side}')
            assert env.sim.stage.GetPrimAtPath(target + cfg.vlnverse_doorways[row]['scene_articulation_root']).HasAPI(UsdPhysics.ArticulationRootAPI)
        env.reset()
        actions = torch.zeros((env.num_envs, env.num_actions), device=env.device)
        torch.cuda.synchronize()
        step_started = time.perf_counter()
        for _ in range(10):
            env.step(actions)
        torch.cuda.synchronize()
        control_step_ms = 1000. * (time.perf_counter() - step_started) / 10
        sensor_shapes = [list(sensor.data.force_matrix_w.shape) for sensor in env.handle_contact_sensors]
        assert sensor_shapes == [[len(chosen), 1, 1, 3]] * 2, sensor_shapes
        assert torch.isfinite(env.door.data.joint_pos).all()
        assert torch.isfinite(env.door.data.body_pos_w).all()
        free, total = torch.cuda.mem_get_info()
        rgb_images = []
        if not args.disable_rgb_cameras:
            import numpy as np
            from PIL import Image
            from legged_gym.scripts.rgb_camera_debug import SimRgbCameraManager
            manager = SimRgbCameraManager(env, args.rgb_camera_config)
            manager.set_episode_camera_configs({row: args.episode_camera_configs[seed]
                for row, seed in enumerate(args.episode_seeds)})
            images = manager.render_images_batch(list(range(env.num_envs)))
            for row, rigs in images.items():
                for name, pixels in rigs.items():
                    pixels = np.asarray(pixels)
                    assert pixels.size and pixels.std() > 2, (row, name, 'blank RGB')
                    path = args.output_dir / f'env_{row}_{name}.png'
                    Image.fromarray(pixels).save(path)
                    rgb_images.append(dict(row=row, rig=name, path=str(path), std=float(pixels.std())))
            assert len(rgb_images) == 2 * env.num_envs, rgb_images
        report = dict(status='initialized_queries_pending', probe='real_environment_binding_and_sensors_not_task_success',
            environments=len(chosen), targets=targets,
            sdk_roots=list(env.door.root_physx_view.prim_paths), sensor_shapes=sensor_shapes,
            initialization_s=initialization_s, control_step_ms=control_step_ms,
            gpu_device_used_mib=(total - free) / (1024**2),
            scene_initialization=env.scene_assembly.initialization_summary,
            rgb_images=rgb_images,
            limitations=['No full task controller or task success acceptance.',
                         'Initial robot poses are fixed in this loading probe.'])
        (args.output_dir / 'initialization_report.json').write_text(json.dumps(report, indent=2) + '\n')
        import omni.physx
        query = omni.physx.get_physx_scene_query_interface()
        room_queries = []
        origins = env.scene.env_origins.detach().cpu().tolist()
        probes = {record['scene_usd_path']: wall_query_probes(record['scene_usd_path'])
                  for record in {row['scene_id']: row for row in chosen}.values()}
        for row, record in enumerate(chosen):
            point = tuple(float(record['center'][axis] + .2 * record['normal_xy'][axis] + origins[row][axis])
                          for axis in range(2)) + (float(record['center'][2] + .25),)
            hit = query.raycast_closest(point, (0., 0., -1.), 1.)
            collision = str(hit.get('collision', ''))
            expected = f'/World/envs/env_{row}/VlnverseScene/'
            assert hit.get('hit') and (collision.startswith(f'/World/envs/env_{row}/')
                                       or collision.startswith('/World/ground/')), (row, point, dict(hit))
            wall_hits = []
            for center, normal in probes[record['scene_usd_path']]:
                for sign in (-1., 1.):
                    start = tuple(float(center[axis] + origins[row][axis] + sign * .05 * normal[axis]) for axis in range(3))
                    direction = tuple(float(-sign * value) for value in normal)
                    hits = []
                    def on_hit(result):
                        hits.append(str(result.collision))
                        return True
                    query.raycast_all(start, direction, .1, on_hit)
                    assert not any('/World/envs/env_' in path and not path.startswith(f'/World/envs/env_{row}/')
                                   for path in hits), (row, start, hits)
                    wall_hits.extend(path for path in hits if path.startswith(expected))
                if wall_hits:
                    break
            assert wall_hits, (row, record['scene_id'], 'No expected wall collider at the source landmark')
            room_queries.append(dict(row=row, scene=record['scene_id'], support_collision=collision,
                                     wall_collisions=wall_hits))
        report.update(status='passed', elapsed_s=time.perf_counter() - started, room_queries=room_queries)
        (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print('COMPILED_SCENE_ENVIRONMENT', json.dumps(report), flush=True)
        sys.stdout.flush()
        os._exit(0)
    except BaseException as error:
        traceback.print_exc()
        (args.output_dir / 'error.json').write_text(json.dumps(dict(type=type(error).__name__, error=str(error))) + '\n')
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == '__main__':
    main()
