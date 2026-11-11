"""Measure a shared handle-assembly normal translation for all selected doors."""
import argparse,json,csv
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed


def measure_one(task):
    import numpy as np
    from pxr import Usd,UsdGeom
    from gr00t.rl.vlnverse_doors.handle_mounting import infer_mount_correction
    entry,frame=task;result=json.loads(Path(entry['result_path']).read_text());record=json.loads(Path(result['source_checkpoint']).read_text());stage=Usd.Stage.Open(record['geometry_usd']);cache=UsdGeom.XformCache();clouds=[];faces=[];paths=[]
    for row in record['meshes']:
        if row['role']!='moving_leaf_including_hardware':continue
        prim=stage.GetPrimAtPath(row['destination_prim']);mesh=UsdGeom.Mesh(prim);p=np.asarray(mesh.GetPointsAttr().Get());xf=np.asarray(cache.GetLocalToWorldTransform(prim));clouds.append(p@xf[:3,:3]+xf[3,:3]);paths.append(row['source_prim'])
        ids=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());offset=0;polygons=[]
        for count in mesh.GetFaceVertexCountsAttr().Get():polygons.append(ids[offset:offset+count]);offset+=count
        faces.append(polygons)
    if 'binding' in result:
        pivot=result['binding']['handle_pivot_world_m'];required=[paths.index(p) for p in result['binding']['handle_mesh_source_prims']]
    else:
        evidence=result['unresolved_handle_review']['evidence'];required=[]
        if not evidence:return dict(asset_id=entry['asset_id'],label=entry['label'],status='exception',reason='no_handle_location_evidence')
        required=[e['mesh_index'] for e in evidence];selected=np.concatenate([clouds[i] for i in required]);pivot=(selected.min(0)+selected.max(0))/2
    fit=infer_mount_correction(clouds,faces,frame['basis_world'],pivot,required)
    return dict(asset_id=entry['asset_id'],label=entry['label'],scene_id=entry['scene_id'],source_checkpoint=result['source_checkpoint'],result_path=entry['result_path'],**fit)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidates',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    entries=json.loads((a.candidates/'summary.json').read_text())['results'];frames={r['asset_id']:r for r in json.loads((a.candidates/'visual_explanations_corrected/frame_audit.json').read_text())['results']};rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        tasks=[pool.submit(measure_one,(r,frames[r['asset_id']])) for r in entries]
        for future in as_completed(tasks):
            rows.append(future.result())
            if len(rows)%100==0:print(len(rows),dict(Counter(r['status'] for r in rows)),flush=True)
    summary=dict(attempted=len(rows),counts=dict(Counter(r['status'] for r in rows)),exceptions=dict(Counter(r['reason'] for r in rows if r['status']=='exception')),results=sorted(rows,key=lambda r:r['asset_id']))
    (a.output/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (a.output/'audit.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['asset_id','label','status','reason','normal_shift_m','residual_p95_m','residual_max_m','source_gap_max_m','source_inset_max_m','fully_seated','fit_objective']);writer.writeheader();writer.writerows({k:r.get(k,'') for k in writer.fieldnames} for r in summary['results'])
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},indent=2))


if __name__=='__main__':main()
