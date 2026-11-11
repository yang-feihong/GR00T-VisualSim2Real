"""Inspect native floor and room-side evidence across the full source inventory.

Measurement points are not robot spawn commands. Missing rooms or uncertain
geometry stays pending and never rejects an asset. Runtime fallback is excluded.
"""
import argparse
import json
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor


def inspect_scene(item):
    import numpy as np
    from pxr import Usd
    from shapely.geometry import Point,Polygon
    from gr00t.rl.vlnverse_doors.ground_support import native_ground_surfaces,inspect_floor_patch
    path,output=item;inventory=json.loads(Path(path).read_text());assets=inventory['assets'];measurements=[];rows=[]
    for asset in assets:
        # Exported group dimensions supply an axis for measurement only.
        # This does not impose a size range or declare other layouts invalid.
        candidates=[g for g in asset['groups'] if g['path'].rsplit('/',1)[-1]!='group_0000']
        if len(candidates)!=1:
            rows.append(dict(asset_id=asset['asset_id'],classification='unclassified',reason='leaf_axis_measurement_pending',asset_rejected=False));continue
        group=candidates[0]
        low,high=np.asarray(group['world_bounds_m'])
        normal=np.asarray(group['principal_normal_xy'])
        measurements.append((asset,(low+high)/2,normal,float(low[2])))
    if measurements:
        source=Path(assets[0]['source_usd']);stage=Usd.Stage.Open(str(source))
        levels=sorted({round(m[3],4) for m in measurements})
        surfaces=native_ground_surfaces(stage,levels)
        rooms_path=source.parent/'rooms.json'
        rooms=json.loads(rooms_path.read_text()) if rooms_path.exists() else []
        if isinstance(rooms,dict):rooms=rooms.get('rooms',[])
        polygons=[Polygon(r['polygon']) for r in rooms]
        for asset,center,normal,level in measurements:
            sides={}
            selected=[dict(r,triangles=r['triangles'][np.abs(r['triangles'][:,:,2].mean(-1)-level)<=.10]) for r in surfaces]
            selected=[r for r in selected if len(r['triangles'])]
            for sign in (-1,1):
                samples=[]
                for distance in (.45,.75,1.05):
                    point=center[:2]+sign*distance*normal
                    floor=inspect_floor_patch(selected,point)
                    floor['measurement_distance_m']=distance
                    floor['rooms']=[dict(index=i,type=rooms[i].get('room_type','unknown')) for i,p in enumerate(polygons) if p.covers(Point(*point))]
                    samples.append(floor)
                sides[str(sign)]=samples
            valid={sign:[s for s in samples if s['all_samples_have_native_physics'] and s['all_samples_have_native_render_geometry'] and s['rooms']] for sign,samples in sides.items()}
            distinct=any(a['index']!=b['index'] for first in valid['-1'] for second in valid['1'] for a in first['rooms'] for b in second['rooms'])
            # Balcony/terrace metadata is outside the indoor task policy even
            # when its native ground exists. Unlabelled room types stay evidence.
            outdoors=any(any(word in room['type'].lower() for word in ('balcony','terrace','outdoor','garden','courtyard')) for samples in sides.values() for s in samples for room in s['rooms'])
            exterior_missing=bool(rooms) and any(all(not s['rooms'] and not s['all_samples_have_native_physics'] and not s['all_samples_have_native_render_geometry'] for s in samples) for samples in sides.values()) and any(s['rooms'] for samples in sides.values() for s in samples)
            classification='exterior' if outdoors or exterior_missing else ('interior' if distinct else 'unclassified')
            rows.append(dict(asset_id=asset['asset_id'],classification=classification,
                reason='native_floor_and_distinct_room_side_evidence' if classification=='interior' else ('outdoor_side_evidence' if classification=='exterior' else 'interior_connection_not_yet_proven'),
                measurement_floor_level_m=level,sides=sides,rooms_metadata_available=bool(rooms),source_usd=str(source),asset_rejected=False,
                robot_spawn_connectivity_validated=False))
    result=dict(scene_id=inventory['scene_id'],assets=rows)
    destination=Path(output)/(inventory['scene_id']+'.json');destination.write_text(json.dumps(result,indent=2)+'\n')
    return dict(scene_id=inventory['scene_id'],asset_count=len(rows),counts=dict(Counter(r['classification'] for r in rows)),result_path=str(destination))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse'))
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();output=args.root/'batch_interior_evidence';output.mkdir(exist_ok=True)
    items=[(str(p),str(output)) for p in sorted((args.root/'all_assets_v2/scenes').glob('*.json'))]
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(inspect_scene,items):
            rows.append(result);print(json.dumps(result),flush=True)
            totals=Counter()
            for row in rows:totals.update(row['counts'])
            (output/'progress.json').write_text(json.dumps(dict(scenes=len(rows),assets=sum(r['asset_count'] for r in rows),counts=dict(totals)),indent=2)+'\n')
    (output/'summary.json').write_text(json.dumps(dict(scenes=len(rows),assets=sum(r['asset_count'] for r in rows),counts=dict(totals),scene_results=rows),indent=2)+'\n')


if __name__=='__main__':main()
