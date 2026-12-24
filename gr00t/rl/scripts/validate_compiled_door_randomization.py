"""Compare scalar-only sampling with actual production CAD spawns, offline."""
import copy
import json
from pathlib import Path


def main():
    from gr00t.rl.apps.manipulation_cli import _parser
    from legged_gym.utils.isaaclab_app import launch_app

    parser = _parser()
    parser.add_argument('--validation-scene', default='kujiale_0120')
    parser.add_argument('--validation-seeds', nargs='+', type=int, default=list(range(1700, 1708)))
    parser.add_argument('--compiled-bank', type=Path)
    args = parser.parse_args()
    args.rgb_camera_config = None
    args.record_video = False
    args.xr_publish_rgb_camera = False
    args.kit_args = ((getattr(args, 'kit_args', '') or '')
        + ' --/UJITSO/datastore/allowLocalDataStore=false'
        + ' --/persistent/physics/useLocalMeshCache=false').strip()
    app = launch_app(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    try:
        import numpy as np
        import isaaclab.sim as sim_utils
        from pxr import UsdGeom, UsdPhysics
        from gr00t.rl.scene.mechanism_assets import activate_scene_mechanisms
        from gr00t.rl.scene.door_parameters import sample_native_door_physics
        from gr00t.rl.vlnverse_doors.scene_compilation import production_scene_configs
        from legged_gym.utils.episode_rng import stream_seed

        catalog = json.loads(Path('/datasets/vlnverse_scenes/door_assets/runtime_doorways.json').read_text())
        records = [r for r in catalog['doorways'] if r['scene_id'] == args.validation_scene]
        configs = production_scene_configs(records)
        chosen = [next(i for i, r in enumerate(records) if r['hinge_side'] == side)
                  for side in sorted({r['hinge_side'] for r in records})]
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=args.device))
        if args.compiled_bank is not None:
            room = UsdGeom.Xform.Define(sim.stage, '/World/CompiledRoom').GetPrim()
            room.GetReferences().AddReference(str(args.compiled_bank / args.validation_scene / 'scene.usda'), '/Root')
        for index in chosen:
            for seed in args.validation_seeds:
                config = copy.deepcopy(configs[index])
                config.random_seed = stream_seed(seed, 'door_physics')
                expected = sample_native_door_physics(config, current_joint_dynamics=True)
                path = '/World/ScalarProbe'
                config.func(path, config)
                root = sim.stage.GetPrimAtPath(path)
                actual = {key: root.GetCustomDataByKey(key) for key in expected}
                mismatches = {key: dict(expected=value, actual=actual[key])
                    for key, value in expected.items()
                    if actual[key] != (value if key in ('doorWeight', 'hingeResistanceBand') else float(np.float32(value)))}
                mass = UsdPhysics.MassAPI(sim.stage.GetPrimAtPath(path + '/door_panel')).GetMassAttr().Get()
                if mass != float(np.float32(expected['doorWeight'])):
                    mismatches['panel_mass'] = dict(expected=float(np.float32(expected['doorWeight'])), actual=mass)
                if args.compiled_bank is not None:
                    relative = '/InteractiveDoors/Door_' + records[index]['asset_id'].split(':')[1]
                    compiled, = activate_scene_mechanisms(sim.stage, '/World/CompiledRoom', [relative], episode_seed=seed)
                    for key in expected:
                        value = compiled.GetCustomDataByKey(key)
                        if value != actual[key]:
                            mismatches['compiled_' + key] = dict(expected=actual[key], actual=value)
                    compiled_mass = UsdPhysics.MassAPI(sim.stage.GetPrimAtPath(str(compiled.GetPath()) + '/door_panel')).GetMassAttr().Get()
                    if compiled_mass != mass:
                        mismatches['compiled_panel_mass'] = dict(expected=mass, actual=compiled_mass)
                results.append(dict(asset_id=records[index]['asset_id'], seed=seed, mismatches=mismatches,
                                    expected=expected, actual=actual))
                sim.stage.RemovePrim(path)
        report = dict(status='passed' if all(not r['mismatches'] for r in results) else 'failed',
                      cases=len(results), results=results)
        (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print('COMPILED_PHYSICS_RANDOMIZATION', report['status'], len(results), flush=True)
        if report['status'] != 'passed':
            raise ValueError('Scalar physics sampling differs from production spawns')
    except BaseException as error:
        import traceback
        traceback.print_exc()
        (args.output_dir / 'error.json').write_text(json.dumps(dict(error_type=type(error).__name__, error=str(error))) + '\n')
        raise
    finally:
        app.close(wait_for_replicator=False)


if __name__ == '__main__':
    main()
