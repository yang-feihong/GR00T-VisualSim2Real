"""Extract complete source single-leaf CAD; leave ambiguous motion explicit."""
import argparse
import json
from pathlib import Path

from gr00t.rl.vlnverse_doors.source_contract import source_structure
from gr00t.rl.vlnverse_doors.source_geometry import extract_source_geometry, audit_saved_geometry


def main():
    from pxr import Usd
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('datasets/auto_open/vlnverse/all_assets_v2'))
    parser.add_argument('--output', type=Path, default=Path('datasets/auto_open/vlnverse/source_geometry_v1'))
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--scene', help='Extract one explicitly selected scene')
    parser.add_argument('--review-only', action='store_true', help='Add uncertain structures while retaining existing single-leaf checkpoints')
    args = parser.parse_args()
    if not 0 <= args.rank < args.workers:
        parser.error('rank must be in [0, workers)')
    args.output.mkdir(parents=True, exist_ok=True)
    inventories=sorted((args.root / 'scenes').glob('*.json'))
    if args.scene:
        inventories=[p for p in inventories if p.stem==args.scene]
        if not inventories:parser.error('requested scene is not in the inventory')
    for inventory in inventories[args.rank::args.workers]:
        data = json.loads(inventory.read_text())
        stage = Usd.Stage.Open(data['assets'][0]['source_usd']) if data['assets'] else None
        if stage is not None:
            stage.SetEditTarget(stage.GetSessionLayer())
        folder = args.output / data['scene_id']
        folder.mkdir(parents=True, exist_ok=True)
        existing_path=folder/'manifest.json'
        existing={r['asset_id']:r for r in json.loads(existing_path.read_text())['assets']} if args.review_only and existing_path.exists() else {}
        rows = []
        for asset in data['assets']:
            structure = source_structure(asset)
            row = dict(asset_id=asset['asset_id'], source_prim=asset['source_prim'], structure=structure)
            if args.review_only and structure['scope_status']=='single_leaf':
                if asset['asset_id'] not in existing:
                    raise ValueError('review-only requires an existing single-leaf checkpoint: '+asset['asset_id'])
                rows.append(existing[asset['asset_id']]);continue
            if structure['scope_status'] in ('single_leaf','leaf_structure_needs_review'):
                name = asset['asset_id'].split(':')[1]
                output_path = folder / (name + '.usdc')
                try:
                    # Anonymous layer prevents overwriting an existing open USD.
                    destination = Usd.Stage.CreateInMemory()
                    row = extract_source_geometry(stage, asset, destination)
                    destination.GetRootLayer().Export(str(output_path))
                    row['saved_geometry_audit'] = audit_saved_geometry(Usd.Stage.Open(str(output_path)), row)
                    row['geometry_usd'] = str(output_path)
                    (folder / (name + '.json')).write_text(json.dumps(row, indent=2) + '\n')
                except Exception as error:
                    row.update(geometry_checkpoint_status='extraction_error', error_type=type(error).__name__, error=str(error))
            else:
                row['geometry_checkpoint_status'] = 'out_of_scope' if structure['scope_status'] == 'multi_leaf_out_of_scope' else 'missing_source_geometry'
            rows.append(row)
        (folder / 'manifest.json').write_text(json.dumps(dict(scene_id=data['scene_id'], assets=rows), indent=2) + '\n')
        print(data['scene_id'], 'assets', len(rows), 'extracted', sum(r.get('geometry_usd') is not None for r in rows), flush=True)


if __name__ == '__main__':
    main()
