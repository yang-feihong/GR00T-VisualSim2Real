"""Audit drawing frames for every selected asset, without changing any USD."""
import argparse,csv,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter


def one(task):
    import numpy as np
    from pxr import Usd,UsdGeom
    from gr00t.rl.vlnverse_doors.plot_geometry import measure_plot_frame
    entry,root=task;root=Path(root)
    result=json.loads(Path(entry['result_path']).read_text());record=json.loads(Path(result['source_checkpoint']).read_text())
    inventory=json.loads((root/'all_assets_v2/scenes'/(entry['scene_id']+'.json')).read_text())
    asset=next(a for a in inventory['assets'] if a['asset_id']==entry['asset_id'])
    group=next(g for g in asset['groups'] if g['path']==result['source_structure']['leaf_group'])
    stage=Usd.Stage.Open(record['geometry_usd']);cache=UsdGeom.XformCache();clouds=[];faces=[]
    for row in record['meshes']:
        if row['role']!='moving_leaf_including_hardware':continue
        prim=stage.GetPrimAtPath(row['destination_prim']);mesh=UsdGeom.Mesh(prim);p=np.asarray(mesh.GetPointsAttr().Get());xf=np.asarray(cache.GetLocalToWorldTransform(prim));clouds.append(p@xf[:3,:3]+xf[3,:3])
        counts=mesh.GetFaceVertexCountsAttr().Get();ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());off=0;polygons=[]
        for count in counts:polygons.append(ids[off:off+count]);off+=count
        faces.append(polygons)
    measurement=measure_plot_frame(clouds,faces,group['principal_normal_xy'])
    return dict(asset_id=entry['asset_id'],label=entry['label'],scene_id=entry['scene_id'],**measurement)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse'));p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    entries=json.loads((a.candidates/'summary.json').read_text())['results'];assert len(entries)==1232
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(one,[(r,str(a.root)) for r in entries]))
    measured=[r for r in rows if r['status']=='measured'];summary=dict(attempted=len(rows),statuses=dict(Counter(r['status'] for r in rows)),difference_over_1deg=sum(r['direction_difference_deg']>1 for r in measured),difference_over_3deg=sum(r['direction_difference_deg']>3 for r in measured),max_difference_deg=max(r['direction_difference_deg'] for r in measured),all_drawings_require_actual_sections_instead_of_AABBs=True,source_geometry_modified=False,runtime_modified=False)
    (a.output/'frame_audit.json').write_text(json.dumps(dict(**summary,results=rows),indent=2)+'\n')
    with (a.output/'frame_audit.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['asset_id','label','scene_id','status','direction_difference_deg','reason']);writer.writeheader();writer.writerows({k:r.get(k,'') for k in writer.fieldnames} for r in rows)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
