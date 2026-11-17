"""Add asset-owned runtime declarations to an unpublished compiled bank."""
import hashlib
import json
from pathlib import Path


def main():
    from gr00t.rl.apps.manipulation_cli import _parser
    from legged_gym.utils.isaaclab_app import launch_app
    parser = _parser()
    parser.add_argument('--compiled-bank', required=True, type=Path)
    args = parser.parse_args()
    args.rgb_camera_config = None
    args.record_video = False
    args.xr_publish_rgb_camera = False
    app = launch_app(args)
    try:
        from gr00t.rl.vlnverse_doors.scene_compilation import production_scene_configs, store_runtime_metadata
        root = Path('/datasets/vlnverse_scenes')
        catalog = json.loads((root / 'door_assets/runtime_doorways.json').read_text())
        by_scene = {}
        for row in catalog['doorways']:
            by_scene.setdefault(row['scene_id'], []).append(row)
        targets = {}
        for scene_id, records in sorted(by_scene.items()):
            directory = args.compiled_bank / scene_id
            receipt = json.loads((directory / 'scene.json').read_text())
            if receipt.get('published') is not False:
                raise ValueError('Only annotate unpublished staged assets')
            manifest_path = directory / 'definitions.json'
            manifest = json.loads(manifest_path.read_text())
            configs = dict(zip((r['asset_id'] for r in records), production_scene_configs(records), strict=True))
            for row, relative in zip(manifest['doors'], receipt['scene_mechanism_paths'], strict=True):
                definition = Path(row['definition'])
                if hashlib.sha256(definition.read_bytes()).hexdigest() != row['definition_sha256']:
                    raise ValueError('Staged definition changed: ' + row['asset_id'])
                metadata = store_runtime_metadata(definition, configs[row['asset_id']])
                row['definition_sha256'] = hashlib.sha256(definition.read_bytes()).hexdigest()
                targets[row['asset_id']] = dict(scene_usd_path=str(directory / 'scene.usda'),
                    scene_mechanism_path=relative, scene_articulation_root=metadata['scene_articulation_root'])
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
            print('ANNOTATED_SCENE_RUNTIME', scene_id, len(targets), flush=True)
        for row in catalog['doorways']:
            row.update(targets[row['asset_id']])
            row['collision_scene_usd'] = row['scene_usd_path']
        catalog['published'] = False
        catalog['diagnostic_only'] = True
        (args.compiled_bank / 'runtime_doorways.json').write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + '\n')
    finally:
        app.close(wait_for_replicator=False)


if __name__ == '__main__':
    main()
