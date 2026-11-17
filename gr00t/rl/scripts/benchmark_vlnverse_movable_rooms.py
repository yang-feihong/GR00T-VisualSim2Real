"""Compare full rooms with original, frozen replacement, and movable doors.

Diagnostic only: no input asset or runtime catalog is modified. Replacement
doors are spawned with the production runtime configuration, not the earlier
standalone articulation proposal. Run each case in a fresh Kit process.
"""
import json
import hashlib
import os
import resource
import time
from pathlib import Path
from types import SimpleNamespace


def validate_fixture_joint_positions(usd_path, positions):
    """Reject an invalid diagnostic fixture before costly room cooking."""
    import math
    import re
    from pxr import Usd, UsdPhysics

    source = Usd.Stage.Open(str(usd_path))
    for prim in source.Traverse():
        if not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        values = [value for expression, value in positions.items() if re.fullmatch(expression, prim.GetName())]
        if len(values) > 1:
            raise ValueError('Ambiguous fixture joint target: ' + prim.GetName())
        value = values[0] if values else 0.
        joint = UsdPhysics.RevoluteJoint(prim)
        low, high = (math.radians(float(attr.Get())) for attr in
                     (joint.GetLowerLimitAttr(), joint.GetUpperLimitAttr()))
        if not low <= value <= high:
            raise ValueError('Invalid fixture joint target: %s %s not in [%s, %s]' %
                             (prim.GetName(), value, low, high))


def main():
    started = time.perf_counter()
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    from gr00t.rl.apps.manipulation_cli import _parser
    from legged_gym.utils.isaaclab_app import launch_app

    parser = _parser()
    parser.add_argument('--benchmark-scene', default='kujiale_0120')
    parser.add_argument('--benchmark-mode', choices=('original', 'frozen', 'movable'), required=True)
    parser.add_argument('--benchmark-copies', type=int, default=1)
    parser.add_argument('--benchmark-steps', type=int, default=1000)
    parser.add_argument('--benchmark-output', type=Path, required=True)
    parser.add_argument('--benchmark-room-source', type=Path,
                        help='Diagnostic merged room layer; never used for the original baseline')
    parser.add_argument('--benchmark-active-door-index', type=int,
                        help='Enable only this catalog door; retain all replacement CAD as static')
    parser.add_argument('--benchmark-mute-door-contacts', action='store_true',
                        help='Diagnostic only: isolate integration from door collision costs')
    parser.add_argument('--benchmark-with-robot', action='store_true',
                        help='Common fixed-base B2Z1 fixture to pay solver startup cost in every group')
    parser.add_argument('--benchmark-verify-room-queries', action='store_true',
                        help='Diagnostic: verify each translated room has its own PhysX floor hit')
    args = parser.parse_args()
    if args.benchmark_copies < 1 or args.benchmark_steps < 100:
        parser.error('Require positive copies and at least 100 measured steps')
    args.rgb_camera_config = None
    args.record_video = False
    args.xr_publish_rgb_camera = False
    args.benchmark_output.parent.mkdir(parents=True, exist_ok=True)
    args.kit_args = ((getattr(args, 'kit_args', '') or '')
                     + ' --/UJITSO/datastore/allowLocalDataStore=false'
                     + ' --/persistent/physics/useLocalMeshCache=false').strip()
    app_started = time.perf_counter()
    app = launch_app(args)
    app_s = time.perf_counter() - app_started
    try:
        import numpy as np
        import torch
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation, ArticulationCfg
        from gr00t.rl.simulator.isaacsim.scene_assets import resolved_vlnverse_scene_path
        from gr00t.rl.simulator.isaacsim.scene_physics import disable_embedded_physics_scenes
        from gr00t.rl.simulator.isaacsim.scene_replication import register_static_room_replication
        from gr00t.rl.scene.door_physics import NativeLatch, NativeLatchCfg
        from gr00t.rl.vlnverse_doors.runtime import configure_scene
        from gr00t.rl.scene.mechanism_assets import freeze_physics_subtree
        from gr00t.rl.scene.mechanism_assets import set_mechanism_physics

        catalog = Path(os.environ.get('VLNVERSE_SCENES_ROOT', '/datasets/vlnverse_scenes')) / 'door_assets/runtime_doorways.json'
        records = [r for r in json.loads(catalog.read_text())['doorways'] if r['scene_id'] == args.benchmark_scene]
        if not records:
            raise ValueError('No catalog doors in requested scene')
        if args.benchmark_active_door_index is not None and (
                args.benchmark_mode != 'movable' or not 0 <= args.benchmark_active_door_index < len(records)):
            raise ValueError('Active index requires movable mode and an in-range door')
        from legged_gym.envs.manip_loco.b2z1_config import B2Z1IsaacLabCfg
        base_cfg = B2Z1IsaacLabCfg()
        if args.benchmark_with_robot:
            validate_fixture_joint_positions(base_cfg.robot.spawn.usd_path,
                                            base_cfg.robot.init_state.joint_pos)
        sim_cfg = base_cfg.sim.replace(device=args.device)
        if args.benchmark_verify_room_queries:
            sim_cfg.enable_scene_query_support = True
        sim = sim_utils.SimulationContext(sim_cfg)
        stage = sim.stage
        torch.cuda.synchronize()
        device_free_start = torch.cuda.mem_get_info()[0]
        assembly_start = time.perf_counter()
        room_roots = []
        scene_path = str(resolved_vlnverse_scene_path(records[0]['source_usd']))
        compiled_room = False
        compiled_paths = {}
        if args.benchmark_room_source:
            if args.benchmark_mode == 'original':
                raise ValueError('Original baseline must use original scene')
            receipt = json.loads(args.benchmark_room_source.with_suffix('.json').read_text())
            if receipt['scene_id'] != args.benchmark_scene or receipt['verified_doors'] != len(records):
                raise ValueError('Merged room receipt does not cover this scene')
            if (receipt['source_sha256'] != hashlib.sha256(Path(records[0]['source_usd']).read_bytes()).hexdigest()
                    or receipt['staged_sha256'] != hashlib.sha256(args.benchmark_room_source.read_bytes()).hexdigest()):
                raise ValueError('Merged room or source scene changed after verification')
            scene_path = str(args.benchmark_room_source.resolve())
            compiled_room = bool(receipt.get('compiled_room'))
            if compiled_room:
                manifest = json.loads(Path(receipt['definition_manifest']).read_text())
                compiled_paths = {row['asset_id']: path for row, path in
                    zip(manifest['doors'], receipt['scene_mechanism_paths'], strict=True)}
        door_cfgs = []
        side_configs = {}
        config_s = 0.
        if compiled_room:
            from legged_gym.envs.manip_loco.training_doorman_scene import build_training_doorman_door_cfg
            for record in records:
                side = record['hinge_side']
                if side not in side_configs:
                    side_configs[side] = build_training_doorman_door_cfg(1, side, physics_only=True,
                        door_open_io=record['door_open_io'])
            door_cfgs = list(enumerate([None] * len(records)))
        elif args.benchmark_mode != 'original':
            config_start = time.perf_counter()
            cfg = SimpleNamespace(scene=SimpleNamespace(env_spacing=64.), doorman_randomize_robot_init=False)
            config_args = SimpleNamespace(episode_seeds=list(range(1700, 1700 + len(records))),
                seed=1700, num_envs=len(records), vlnverse_source_doorways=records,
                doorman_source_asset_snapshots=None, door_motion='push',
                doorman_door_open_io='in', disable_rgb_cameras=True)
            configure_scene(cfg, config_args)
            for group, indices in cfg.doorman_door_groups:
                side_configs[group.spawn.assets_cfg[0].articulation_root_name.removeprefix('root_')] = group
                for asset in group.spawn.assets_cfg:
                    for name in ('mass_props', 'rigid_props', 'collision_props', 'activate_contact_sensors'):
                        value = getattr(group.spawn, name, None)
                        if value is not None and hasattr(asset, name):
                            setattr(asset, name, value)
                door_cfgs.extend(zip(indices, group.spawn.assets_cfg))
            door_cfgs.sort(key=lambda pair: pair[0])
            config_s = time.perf_counter() - config_start
        doors = []
        sides = set()
        moving_paths = {}
        variants = []
        for copy_index in range(args.benchmark_copies):
            env_path = '/World/envs/env_%d' % copy_index
            origin = Gf.Vec3d((copy_index % 10) * 64., (copy_index // 10) * 64., 0.)
            UsdGeom.Xform.Define(stage, env_path).AddTranslateOp().Set(origin)
            root_path = env_path + '/Room'
            root = stage.DefinePrim(root_path, 'Xform')
            root.GetReferences().AddReference(scene_path, '/Root')
            replacements = []
            for index, asset in door_cfgs:
                record = records[index]
                relative = record['source_prim'].removeprefix('/Root')
                stage.GetPrimAtPath(root_path + relative).SetActive(False)
                replacements.append(relative)
                side = record['hinge_side']
                path = (root_path + compiled_paths[record['asset_id']] if compiled_room else
                        env_path + '/Doors/' + side + '/Door_%d' % index)
                if not compiled_room:
                    asset.func(path, asset)
                active = (args.benchmark_mode == 'movable' and (
                    args.benchmark_active_door_index is None or args.benchmark_active_door_index == index))
                if compiled_room:
                    set_mechanism_physics(stage.GetPrimAtPath(path), 'dynamic' if active else 'static')
                if active:
                    sides.add(side)
                    moving_paths.setdefault(side, []).append(index)
                elif not compiled_room:
                    freeze_physics_subtree(stage, path)
                if args.benchmark_mute_door_contacts:
                    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
                        if prim.HasAPI(UsdPhysics.CollisionAPI):
                            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            room_roots.append((root_path, scene_path))
            variants.append(tuple(replacements))
        if args.benchmark_mode == 'movable':
            for side in sorted(sides):
                indices = sorted(set(moving_paths[side]))
                names = ([records[index]['asset_id'].split(':')[1] for index in indices]
                         if compiled_room else list(map(str, indices)))
                pattern = '(' + '|'.join(names) + ')'
                prefix = ('/World/envs/env_.*/Room/InteractiveDoors/Door_' if compiled_room else
                          '/World/envs/env_.*/Doors/' + side + '/Door_')
                doors.append(Articulation(side_configs[side].replace(
                    prim_path=prefix + pattern,
                    spawn=None)))
        robot = None
        if args.benchmark_with_robot:
            # The same real robot stays outside the room in every group. This
            # isolates door overhead from first-articulation solver activation.
            robot_cfg = base_cfg.robot.replace(
                prim_path='/World/envs/env_.*/BenchmarkRobot',
                init_state=base_cfg.robot.init_state.replace(pos=(-40., -40., 2.)))
            robot_cfg.spawn.articulation_props.fix_root_link = True
            robot = Articulation(robot_cfg)
        disable_embedded_physics_scenes(stage, room_roots)
        replication = register_static_room_replication(stage, [(root, (source, removed))
            for (root, source), removed in zip(room_roots, variants)])
        counts = dict(rigid_bodies=0, articulation_roots=0, joints=0, enabled_colliders=0)
        authored_root_positions = {}
        authored_root_orientations = {}
        authored_transforms = UsdGeom.XformCache()
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                authored_root_positions[str(prim.GetPath())] = list(
                    authored_transforms.GetLocalToWorldTransform(prim).ExtractTranslation())
                quaternion = authored_transforms.GetLocalToWorldTransform(prim).ExtractRotationQuat()
                authored_root_orientations[str(prim.GetPath())] = [quaternion.GetReal(), *quaternion.GetImaginary()]
            counts['rigid_bodies'] += int(prim.HasAPI(UsdPhysics.RigidBodyAPI)
                and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is not False)
            counts['articulation_roots'] += int(prim.HasAPI(UsdPhysics.ArticulationRootAPI))
            counts['joints'] += int(prim.IsA(UsdPhysics.Joint)
                and UsdPhysics.Joint(prim).GetJointEnabledAttr().Get() is not False)
            counts['enabled_colliders'] += int(prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False)
        assembly_s = time.perf_counter() - assembly_start
        print('ROOM_BENCH_ASSEMBLED', args.benchmark_mode, args.benchmark_scene, counts, flush=True)
        reset_start = time.perf_counter()
        sim.reset()
        torch.cuda.synchronize()
        reset_s = time.perf_counter() - reset_start
        init_total_s = time.perf_counter() - started
        print('ROOM_BENCH_RESET', reset_s, flush=True)
        dt = sim.get_physics_dt()
        if robot is not None:
            robot.set_joint_position_target(robot.data.default_joint_pos)
            robot.write_data_to_sim()
        latch_groups = [(door, NativeLatch(NativeLatchCfg(unlocked_damping_nm_s_per_rad=0.)),
                         door.joint_names.index('hinge_joint'), door.joint_names.index('handle_joint'))
                        for door in doors]
        efforts = [torch.zeros_like(door.data.joint_pos) for door in doors]

        def step(*, controls=True, moving=False):
            if controls:
                for (door, latch, hinge, handle), effort in zip(latch_groups, efforts):
                    state = latch.step(door.data.joint_pos[:, hinge], door.data.joint_vel[:, hinge], door.data.joint_pos[:, handle])
                    effort.zero_()
                    effort[:, hinge] = state['hinge_effort_nm']
                    if moving:
                        effort[:, hinge] += 10.
                        effort[:, handle] = 3.
                    door.set_joint_effort_target(effort)
                    door.write_data_to_sim()
            sim.step(render=False)
            if robot is not None:
                robot.update(dt)
            for door in doors:
                door.update(dt)

        for _ in range(100):
            step()
        torch.cuda.synchronize()
        def root_drift(asset):
            expected = torch.tensor([authored_root_positions[str(path)]
                for path in asset.root_physx_view.prim_paths], device=args.device)
            return float(torch.linalg.vector_norm(asset.data.root_pos_w - expected, dim=-1).max())

        root_drifts = [root_drift(asset) for asset in ([robot] if robot is not None else []) + doors]
        rotation_drifts = []
        for asset in ([robot] if robot is not None else []) + doors:
            expected = torch.tensor([authored_root_orientations[str(path)]
                for path in asset.root_physx_view.prim_paths], device=args.device, dtype=torch.float64)
            actual = asset.data.root_quat_w.to(torch.float64)
            expected = torch.nn.functional.normalize(expected, dim=-1)
            actual = torch.nn.functional.normalize(actual, dim=-1)
            angle = 2. * torch.acos((actual * expected).sum(-1).abs().clamp(max=1.))
            rotation_drifts.append(float(angle.max()))
        if any(error > .002 for error in root_drifts):
            raise RuntimeError('Fixed-root placement changed during warmup: ' + repr(root_drifts))
        if any(error > .0001 for error in rotation_drifts):
            raise RuntimeError('Fixed-root orientation changed during warmup: ' + repr(rotation_drifts))
        free_after_reset = torch.cuda.mem_get_info()[0]
        room_queries = []
        if args.benchmark_verify_room_queries:
            import omni.physx
            interface = omni.physx.get_physx_scene_query_interface()
            record = records[0]
            for copy_index in range(args.benchmark_copies):
                offset = ((copy_index % 10) * 64., (copy_index // 10) * 64.)
                origin = tuple(float(record['center'][i] + .2 * record['normal_xy'][i] + offset[i])
                               for i in range(2)) + (float(record['center'][2] + .25),)
                hit = interface.raycast_closest(origin, (0., 0., -1.), 1.)
                collision = str(hit.get('collision', ''))
                expected = '/World/envs/env_%d/Room/' % copy_index
                if not hit.get('hit') or not collision.startswith(expected):
                    raise RuntimeError('Room replication query failed: ' + repr((origin, dict(hit))))
                room_queries.append(dict(copy=copy_index, origin=origin, collision=collision,
                                         distance=float(hit['distance'])))
        blocks = []
        block_steps = min(100, args.benchmark_steps)
        for begin in range(0, args.benchmark_steps, block_steps):
            count = min(block_steps, args.benchmark_steps - begin)
            torch.cuda.synchronize()
            stamp = time.perf_counter()
            for _ in range(count):
                step(controls=False)
            torch.cuda.synchronize()
            blocks.append((time.perf_counter() - stamp) / count)
        controlled_blocks = []
        if doors:
            for _ in range(5):
                torch.cuda.synchronize()
                stamp = time.perf_counter()
                for _ in range(100):
                    step()
                torch.cuda.synchronize()
                controlled_blocks.append((time.perf_counter() - stamp) / 100)
        moving_blocks = []
        if doors:
            for _ in range(5):
                torch.cuda.synchronize()
                stamp = time.perf_counter()
                for _ in range(100):
                    step(moving=True)
                torch.cuda.synchronize()
                moving_blocks.append((time.perf_counter() - stamp) / 100)
        motion = [dict(instances=door.num_instances, joint_names=door.joint_names,
            joint_min_rad=door.data.joint_pos.min(dim=0).values.tolist(),
            joint_max_rad=door.data.joint_pos.max(dim=0).values.tolist(),
            finite=bool(torch.isfinite(door.data.joint_pos).all())) for door in doors]
        result = dict(scene_id=args.benchmark_scene, mode=args.benchmark_mode,
            copies=args.benchmark_copies, doors_per_room=len(records),
            movable_door_count=sum(door.num_instances for door in doors),
            active_door_index=args.benchmark_active_door_index,
            diagnostic_contacts_muted=args.benchmark_mute_door_contacts,
            common_robot_fixture=bool(robot is not None),
            physics_solver=dict(max_position_iterations=sim_cfg.physx.max_position_iteration_count,
                                max_velocity_iterations=sim_cfg.physx.max_velocity_iteration_count),
            physics_dt_s=dt, app_s=app_s, assembly_s=assembly_s, production_config_s=config_s,
            reset_s=reset_s, init_total_s=init_total_s,
            runtime_setup_s=init_total_s - app_s - assembly_s - reset_s,
            step_mean_ms=float(np.mean(blocks) * 1000), step_blocks_ms=[b * 1000 for b in blocks],
            controlled_step_mean_ms=float(np.mean(controlled_blocks) * 1000) if controlled_blocks else None,
            controlled_blocks_ms=[b * 1000 for b in controlled_blocks],
            moving_step_mean_ms=float(np.mean(moving_blocks) * 1000) if moving_blocks else None,
            moving_blocks_ms=[b * 1000 for b in moving_blocks], motion=motion,
            device_used_after_reset_mib=(torch.cuda.mem_get_info()[1] - free_after_reset) / 2**20,
            device_init_increment_mib=(device_free_start - free_after_reset) / 2**20,
            process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            counts=counts, physics_sources=getattr(replication, 'parsed_source_units', None),
            physics_units=getattr(replication, 'total_units', None),
            merged_clearance=bool(args.benchmark_room_source),
            loaded_compiled_room=compiled_room,
            fixed_root_max_drift_m=max(root_drifts, default=0.),
            fixed_root_max_rotation_drift_rad=max(rotation_drifts, default=0.),
            room_query_checks=room_queries,
            inputs=dict(script_sha256=script_sha256,
                catalog_sha256=hashlib.sha256(catalog.read_bytes()).hexdigest(),
                scene_usd=scene_path,
                scene_sha256=hashlib.sha256(Path(scene_path).read_bytes()).hexdigest(),
                physics_seeds=list(range(1700, 1700 + len(records))),
                asset_ids=[r['asset_id'] for r in records]),
            limitations=['No camera or task controller; common_robot_fixture records whether a fixed-base robot is present.',
                'Latch and effort operations use two batched articulation views, grouped by hinge side.',
                'Merged per-door room clearance is applied only when merged_clearance is true.',
                'Device memory includes renderer and any other processes on the selected GPU.'])
        args.benchmark_output.write_text(json.dumps(result, indent=2) + '\n')
        print('ROOM_BENCH_RESULT', json.dumps(result), flush=True)
        print('ROOM_BENCH_STOP', flush=True)
        sim.stop()
        if replication:
            replication.close()
    except BaseException as error:
        import traceback
        traceback.print_exc()
        failure = dict(error_type=type(error).__name__, error=str(error),
                       scene_id=args.benchmark_scene, mode=args.benchmark_mode)
        args.benchmark_output.with_suffix('.error.json').write_text(json.dumps(failure, indent=2) + '\n')
        print('ROOM_BENCH_ERROR', json.dumps(failure), flush=True)
        raise
    finally:
        print('ROOM_BENCH_APP_CLOSE', flush=True)
        app.close(wait_for_replicator=False)


if __name__ == '__main__':
    main()
