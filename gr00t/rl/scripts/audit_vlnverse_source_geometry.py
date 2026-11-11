"""Reopen and audit the entire generated bank, independent of extraction jobs."""
import argparse
import json
from collections import Counter
from pathlib import Path

from gr00t.rl.vlnverse_doors.source_geometry import audit_saved_geometry


def main():
    from pxr import Usd
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('datasets/auto_open/vlnverse/source_geometry_v1'))
    parser.add_argument('--inventory', type=Path, default=Path('datasets/auto_open/vlnverse/all_assets_v2'))
    args=parser.parse_args()
    assets=[];scenes=[];errors=[];mesh_count=0;maximum_error=0.
    for inventory in sorted((args.inventory/'scenes').glob('*.json')):
        name=inventory.stem;manifest=args.root/name/'manifest.json'
        if not manifest.exists():
            errors.append(dict(scene=name,error='missing_scene_manifest'));continue
        records=json.loads(manifest.read_text())['assets']
        expected={r['asset_id'] for r in json.loads(inventory.read_text())['assets']}
        if {r['asset_id'] for r in records}!=expected:
            errors.append(dict(scene=name,error='asset_set_does_not_match_inventory'))
        scenes.append(name)
        for row in records:
            if 'geometry_usd' in row:
                try:
                    audit=audit_saved_geometry(Usd.Stage.Open(row['geometry_usd']),row)
                    row['saved_geometry_audit']=audit
                    row['geometry_checkpoint_status']='all_source_geometry_preserved'
                    mesh_count+=audit['mesh_count']
                    maximum_error=max(maximum_error,audit['max_world_vertex_error_m'])
                    (args.root/name/(row['asset_id'].split(':')[1]+'.json')).write_text(json.dumps(row,indent=2)+'\n')
                except Exception as error:
                    errors.append(dict(asset_id=row['asset_id'],error=str(error)))
            elif row.get('geometry_checkpoint_status')=='extraction_error':
                errors.append(dict(asset_id=row['asset_id'],error=row['error']))
            assets.append(row)
        manifest.write_text(json.dumps(dict(scene_id=name,assets=records),indent=2)+'\n')
    summary=dict(scene_count=len(scenes),asset_count=len(assets),
        structure_counts=dict(Counter(r['structure']['scope_status'] for r in assets)),
        geometry_checkpoint_counts=dict(Counter(r['geometry_checkpoint_status'] for r in assets)),
        verified_source_mesh_count=mesh_count,max_world_vertex_error_m=maximum_error,
        saved_geometry_audit_errors=errors,geometry_audit_complete=not errors,
        dynamic_adaptation_verified=False,source_opening_directions_verified=False,
        meaning='complete CAD preservation only; not a claim of functional door or robot success')
    (args.root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
