"""Audit native floor on both sides of current operational doorway candidates."""
import json
from pathlib import Path


def main():
    from pxr import Usd
    from shapely.geometry import Point,Polygon
    from gr00t.rl.vlnverse_doors.ground_support import native_ground_surfaces,inspect_floor_patch
    data=json.loads(Path('gr00t/rl/config/vlnverse/doorways.json').read_text())
    stages={};rows=[]
    for record in data['doorways']:
        source=record['source_usd']
        if not source.startswith('/'):source='/datasets/vlnverse_scenes/'+source
        if source not in stages:
            stage=Usd.Stage.Open(source)
            stages[source]=native_ground_surfaces(stage)
        sides={}
        for sign,anchor in record['approach_anchors_xy'].items():
            result=inspect_floor_patch(stages[source],anchor)
            result['rooms']=[dict(index=i,type=room['room_type']) for i,room in enumerate(record.get('rooms',[])) if Polygon(room['polygon']).covers(Point(*anchor))]
            sides[sign]=result
        row=dict(id=record['id'],source_prim=record['source_prim'],sides=sides,
                 both_sides_native_physics_and_render=all(s['all_samples_have_native_physics'] and s['all_samples_have_native_render_geometry'] for s in sides.values()))
        rows.append(row)
        print(record['id'],{sign:(s['all_samples_have_native_physics'],s['all_samples_have_native_render_geometry'],s['rooms']) for sign,s in sides.items()},flush=True)
    output=Path('datasets/auto_open/vlnverse/exterior_ground_inspection');output.mkdir(exist_ok=True)
    (output/'current_catalog_native_floor.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
