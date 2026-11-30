"""Compile staged common scene mechanisms using the existing production recipe."""
import json
import os
import hashlib
import resource
import time
from pathlib import Path


def main():
    from gr00t.rl.apps.manipulation_cli import _parser
    from legged_gym.utils.isaaclab_app import launch_app

    parser = _parser()
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--compile-scene')
    selection.add_argument('--all-scenes', action='store_true')
    parser.add_argument('--clearance-bank', type=Path)
    parser.add_argument('--compiled-output', type=Path, required=True)
    args = parser.parse_args()
    args.rgb_camera_config = None
    args.record_video = False
    args.xr_publish_rgb_camera = False
    args.kit_args = ((getattr(args, 'kit_args', '') or '')
        + ' --/UJITSO/datastore/allowLocalDataStore=false'
        + ' --/persistent/physics/useLocalMeshCache=false').strip()
    app = launch_app(args)
    try:
        import isaaclab.sim as sim_utils
        from gr00t.rl.vlnverse_doors.scene_compilation import compile_scene_definitions, assemble_compiled_room

        catalog = Path(os.environ.get('VLNVERSE_SCENES_ROOT', '/datasets/vlnverse_scenes')) / 'door_assets/runtime_doorways.json'
        digest = hashlib.sha256(catalog.read_bytes()).hexdigest()
        records = json.loads(catalog.read_text())['doorways']
        if args.compile_scene:
            records = [r for r in records if r['scene_id'] == args.compile_scene]
        if not records:
            raise ValueError('No configured doors in scene')
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=args.device))
        if not args.all_scenes:
            result = compile_scene_definitions(sim.stage, records, args.compiled_output)
            print('SCENE_MECHANISMS_COMPILED', json.dumps(dict(scene_id=args.compile_scene,
                doors=len(result['doors']), receipt=str(args.compiled_output / 'definitions.json'))), flush=True)
        else:
            if args.clearance_bank is None:
                raise ValueError('Full compilation requires a verified room-clearance bank')
            previous = json.loads((args.clearance_bank / 'progress.json').read_text())
            if previous['catalog_sha256'] != digest or previous['verified_doors'] != len(records):
                raise ValueError('Room-clearance bank is incomplete or belongs to a different catalog')
            groups = {}
            for record in records:
                groups.setdefault(record['scene_id'], []).append(record)
            results = []
            started = time.monotonic()
            args.compiled_output.mkdir(parents=True, exist_ok=True)
            for scene_id, rows in sorted(groups.items()):
                stamp = time.monotonic()
                folder = args.compiled_output / scene_id
                try:
                    if hashlib.sha256(catalog.read_bytes()).hexdigest() != digest:
                        raise ValueError('Runtime catalog changed during compilation')
                    definitions = compile_scene_definitions(sim.stage, rows, folder)
                    room = folder / 'scene.usda'
                    if not room.exists():
                        assemble_compiled_room(args.clearance_bank / (scene_id + '.usda'),
                                               folder / 'definitions.json', room, records=rows)
                    else:
                        saved = json.loads(room.with_suffix('.json').read_text())
                        if hashlib.sha256(room.read_bytes()).hexdigest() != saved['staged_sha256']:
                            raise ValueError('Previously assembled room changed')
                        from pxr import Usd
                        from gr00t.rl.vlnverse_doors.initial_clearance import clear_compiled_frames
                        if clear_compiled_frames(Usd.Stage.Open(str(room)), rows, verify_only=True):
                            raise ValueError('Previously assembled room has neighbouring frame overlap; stage a new bank')
                    results.append(dict(scene_id=scene_id, status='verified', doors=len(definitions['doors']),
                        output=str(room), elapsed_s=time.monotonic() - stamp))
                except Exception as error:
                    results.append(dict(scene_id=scene_id, status='failed', error_type=type(error).__name__,
                        error=str(error), elapsed_s=time.monotonic() - stamp))
                progress = dict(target_scenes=len(groups), target_doors=len(records),
                    finished_scenes=len(results), verified_scenes=sum(r['status'] == 'verified' for r in results),
                    verified_doors=sum(r.get('doors', 0) for r in results if r['status'] == 'verified'),
                    elapsed_s=time.monotonic() - started, catalog_sha256=digest,
                    process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    diagnostic_only=True, published=False, results=results)
                temporary = args.compiled_output / 'progress.json.tmp'
                temporary.write_text(json.dumps(progress, indent=2) + '\n')
                temporary.replace(args.compiled_output / 'progress.json')
                print('SCENE_COMPILATION_BANK', json.dumps({k: v for k, v in progress.items() if k != 'results'}), flush=True)
                app.update()
            if progress['verified_doors'] != len(records):
                raise ValueError('Compiled bank incomplete; no source assets published')
    except BaseException as error:
        import traceback
        traceback.print_exc()
        args.compiled_output.mkdir(parents=True, exist_ok=True)
        (args.compiled_output / 'compile_error.json').write_text(json.dumps(dict(
            error_type=type(error).__name__, error=str(error)), indent=2) + '\n')
        print('SCENE_MECHANISMS_COMPILE_ERROR', str(error), flush=True)
        raise
    finally:
        app.close(wait_for_replicator=False)


if __name__ == '__main__':
    main()
