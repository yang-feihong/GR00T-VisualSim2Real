"""Re-evaluate all atlas doors without modifying assets or robot runtime."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('PXR_WORK_THREAD_LIMIT','1')
import argparse
import json
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from gr00t.rl.vlnverse_doors.atlas_rules import passage_structure,resolve_exterior,reconcile_boundary_evidence


def refine_scene(item):
    from pxr import Usd,UsdGeom
    import numpy as np
    from gr00t.rl.vlnverse_doors.catalog import mesh_triangles
    from gr00t.rl.vlnverse_doors.dimensions import activate_descendants
    from gr00t.rl.vlnverse_doors.frame_sweep import probe_sections
    from gr00t.rl.scripts.inspect_vlnverse_atlas_evidence import measure_asset
    source,root,output,scopes=item;root=Path(root);output=Path(output)
    inventory=json.loads(Path(source).read_text())
    scene=inventory['scene_id'];old=root/'annotated_atlas_20261109/enclosure_evidence'/(scene+'.json')
    if (output/'enclosure_evidence'/(scene+'.json')).exists():old=output/'enclosure_evidence'/(scene+'.json')
    evidence=json.loads(old.read_text());rows={r['asset_id']:r for r in evidence['assets']}
    stage=None;new=[];errors=[];scope_rows=[]
    for asset in inventory['assets']:
        key=asset['asset_id'];row=rows[key];scope=passage_structure(asset,scopes[key]);scope_rows.append(scope|{'asset_id':key})
        row['scope']=scope['scope_status'];row['leaf_count']=scope.get('leaf_count');row['structure_evidence']=scope
        row['upper_panel_groups']=scope.get('upper_panel_groups',[])
        if scope.get('leaf_group'):
            row['leaf_measurement']=measure_asset(asset,scope)
            row['passage_hinges']=[m for m in asset['hinge_markers'] if m['path']==scope.get('hinge_marker')]
        row['classification_before_refinement']=row['classification']
        reconcile_boundary_evidence(row)
        resolve_exterior(row,evidence.get('rooms',[]),evidence.get('geometry_regions',[])+evidence.get('building_regions',[]))
        if scope['scope_status']!='single_leaf' or scopes[key]['scope_status']=='single_leaf':continue
        if (output/'frame_motion_evidence'/scene/(key.split(':')[1]+'.json')).exists():
            new.append(key)
            continue
        try:
            if stage is None:
                stage=Usd.Stage.Open(asset['source_usd']);stage.SetEditTarget(stage.GetSessionLayer())
            prim=stage.GetPrimAtPath(asset['source_prim']);changed=activate_descendants(stage,prim)
            try:
                cache=UsdGeom.XformCache();frame=[];leaf=[]
                for mesh in asset['meshes']:
                    group=mesh.get('group','')
                    if group!=scope['leaf_group'] and not group.endswith('/group_0000'):continue
                    triangles=mesh_triangles(stage.GetPrimAtPath(mesh['path']),cache)
                    if len(triangles):(leaf if group==scope['leaf_group'] else frame).append(triangles)
                cloud=np.concatenate(leaf).reshape(-1,3);low,high=cloud[:,2].min(),cloud[:,2].max()
                heights=low+(high-low)*np.array([.23,.53,.79])
                probe=probe_sections(frame,leaf,row['passage_hinges'][0]['world_position_m'][:2],heights) if frame else dict(status='source_has_no_separate_frame_stop_geometry',source_opening_direction_verified=False)
                target=output/'frame_motion_evidence'/scene;target.mkdir(parents=True,exist_ok=True)
                (target/(key.split(':')[1]+'.json')).write_text(json.dumps(dict(asset_id=key,frame_probe=probe,authored_motion_evidence={'status':'no_authored_usd_physics_joints'},source_usd=asset['source_usd'],leaf_group=scope['leaf_group']),indent=2)+'\n')
                new.append(key)
            finally:
                for path in reversed(changed):stage.GetPrimAtPath(path).SetActive(False)
        except Exception as error:errors.append(dict(asset_id=key,error=str(error)))
    target=output/'enclosure_evidence';target.mkdir(parents=True,exist_ok=True)
    (target/(scene+'.json')).write_text(json.dumps(evidence,indent=2)+'\n')
    return dict(scene=scene,assets=len(rows),scope_counts=dict(Counter(r['scope'] for r in rows.values())),counts=dict(Counter(r['classification'] for r in rows.values())),new_probes=new,probe_errors=errors,scopes=scope_rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse'))
    p.add_argument('--output',type=Path,default=Path('datasets/auto_open/vlnverse/annotated_atlas_20261109_v3'))
    p.add_argument('--workers',type=int,default=2);p.add_argument('--scenes',nargs='*');a=p.parse_args()
    scopes={r['asset_id']:r for r in json.loads((a.root/'all_assets_v2/single_leaf_scope.json').read_text())['assets']}
    items=[(str(f),str(a.root),str(a.output),scopes) for f in sorted((a.root/'all_assets_v2/scenes').glob('*.json')) if not a.scenes or f.stem in a.scenes]
    results=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(refine_scene,item) for item in items]):
            result=future.result();results.append(result)
            print(result['scene'],'new probes',len(result['new_probes']),'errors',len(result['probe_errors']),flush=True)
    scopes=[s for r in results for s in r.pop('scopes')]
    (a.output/'single_leaf_scope.json').write_text(json.dumps({'assets':scopes},indent=2)+'\n')
    (a.output/'enclosure_evidence/summary.json').write_text(json.dumps(dict(scenes=len(results),results=results),indent=2)+'\n')
    print(dict(scenes=len(results),scope_counts=dict(Counter(r['scope_status'] for r in scopes)),probe_errors=sum(len(r['probe_errors']) for r in results)),flush=True)


if __name__=='__main__':main()
