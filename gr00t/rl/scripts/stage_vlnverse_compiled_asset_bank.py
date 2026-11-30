"""Relocate verified compilation output into the asset store, without publishing."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiled-bank', required=True, type=Path)
    parser.add_argument('--clearance-bank', required=True, type=Path)
    parser.add_argument('--asset-root', type=Path, default=Path('/datasets/vlnverse_scenes'))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    from pxr import Sdf, Usd, UsdPhysics
    from gr00t.rl.scene.mechanism_assets import activate_scene_mechanisms
    from gr00t.rl.vlnverse_doors.scene_compilation import assemble_compiled_room, store_motion_metadata

    asset_root = args.asset_root.resolve()
    output = args.output.resolve()
    if asset_root not in output.parents:
        raise ValueError('Compiled assets must be staged inside the asset directory')
    if output.exists():
        raise FileExistsError('Refuse to replace an existing staged bank: ' + str(output))
    catalog_path = asset_root / 'door_assets/runtime_doorways.json'
    catalog = json.loads(catalog_path.read_text())
    records = {row['asset_id']: row for row in catalog['doorways']}
    scenes = sorted({row['scene_id'] for row in records.values()})
    compiled_progress = json.loads((args.compiled_bank / 'progress.json').read_text())
    clearance_progress = json.loads((args.clearance_bank / 'progress.json').read_text())
    for progress in (compiled_progress, clearance_progress):
        if (progress.get('verified_scenes') != len(scenes)
                or progress.get('verified_doors') != len(records)
                or progress.get('catalog_sha256') != digest(catalog_path)):
            raise ValueError('Input bank is incomplete or belongs to a different catalog')
    output.mkdir(parents=True)
    started = time.perf_counter()
    completed = []
    for scene_id in scenes:
        source = args.compiled_bank / scene_id
        manifest = json.loads((source / 'definitions.json').read_text())
        directory = output / scene_id
        definitions = directory / 'mechanisms'
        definitions.mkdir(parents=True)
        if manifest['scene_id'] != scene_id:
            raise ValueError('Definition manifest scene mismatch')
        for row in manifest['doors']:
            original = Path(row['definition'])
            if digest(original) != row['definition_sha256']:
                raise ValueError('Definition changed before relocation: ' + row['asset_id'])
            target = definitions / original.name
            shutil.copy2(original, target)
            row['motion'] = store_motion_metadata(target, records[row['asset_id']])
            row['definition'] = str(target)
            row['definition_sha256'] = digest(target)
            layer = Sdf.Layer.FindOrOpen(str(target))
            if any('/workspace/' in path for path in layer.GetExternalReferences()):
                raise ValueError('Compiled definition still depends on the code workspace')
        write_json(directory / 'definitions.json', manifest)
        clearance_source = args.clearance_bank / (scene_id + '.usda')
        clearance = directory / 'clearance.usda'
        receipt = json.loads(clearance_source.with_suffix('.json').read_text())
        if digest(clearance_source) != receipt['staged_sha256']:
            raise ValueError('Clearance changed before relocation: ' + scene_id)
        shutil.copy2(clearance_source, clearance)
        receipt.update(staged=str(clearance), staged_sha256=digest(clearance))
        write_json(clearance.with_suffix('.json'), receipt)
        assembled = assemble_compiled_room(clearance, directory / 'definitions.json', directory / 'scene.usda',
            records=[records[row['asset_id']] for row in manifest['doors']])
        stage = Usd.Stage.Open(str(directory / 'scene.usda'))
        paths = assembled['scene_mechanism_paths']
        for path, row in zip(paths, manifest['doors'], strict=True):
            prim = stage.GetPrimAtPath('/Root' + path)
            if list(prim.GetCustomDataByKey('scene_mechanism_motion')['supported_motions']) != row['motion']['supported_motions']:
                raise ValueError('Assembled scene lost its motion declaration')
        activate_scene_mechanisms(stage, '/Root', paths)
        active = sum(prim.HasAPI(UsdPhysics.ArticulationRootAPI) for prim in stage.Traverse())
        if active != len(paths):
            raise ValueError('Not every registered mechanism became dynamic: ' + scene_id)
        activate_scene_mechanisms(stage, '/Root', [])
        if any(prim.HasAPI(UsdPhysics.ArticulationRootAPI) for prim in stage.Traverse()):
            raise ValueError('An unselected articulation remained dynamic: ' + scene_id)
        # Selection checks author only the disposable in-memory scene, not disk.
        completed.append(dict(scene_id=scene_id, doors=len(paths), scene=str(directory / 'scene.usda')))
        write_json(output / 'progress.json', dict(published=False, status='validating',
            completed_scenes=len(completed), total_scenes=len(scenes),
            completed_doors=sum(row['doors'] for row in completed), elapsed_s=time.perf_counter() - started))
        print('STAGED_ASSET_SCENE', scene_id, len(completed), len(scenes), flush=True)
    if sum(row['doors'] for row in completed) != len(records):
        raise ValueError('Relocated bank does not cover the complete catalog')
    write_json(output / 'progress.json', dict(published=False, status='staged_validated',
        completed_scenes=len(completed), total_scenes=len(scenes), completed_doors=len(records),
        elapsed_s=time.perf_counter() - started, scenes=completed))


if __name__ == '__main__':
    main()
