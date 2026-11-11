"""Reopen lossless mesh partitions and exercise all new handles kinematically."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def audit_one(task):
    from pxr import Usd,UsdGeom,Gf
    from gr00t.rl.vlnverse_doors.native_articulation import audit_native_initial_geometry
    result_path,category=task;result=json.loads(Path(result_path).read_text())
    if result['status']!='articulation_candidate_generated':raise ValueError('target_handle_not_generated:'+result['asset_id'])
    assembly=result['assembly'];stage=Usd.Stage.Open(result['generated_usd']);stage.SetEditTarget(stage.GetSessionLayer());initial_audit=audit_native_initial_geometry(stage,assembly['copied_geometry']);cache=UsdGeom.XformCache();initial={}
    for row in assembly['copied_geometry']:
        prim=stage.GetPrimAtPath(row['destination_prim'])
        if not prim.IsA(UsdGeom.Mesh):continue
        points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get());xf=np.asarray(cache.GetLocalToWorldTransform(prim));initial[row['destination_prim']]=points@xf[:3,:3]+xf[3,:3]
    normal=np.r_[np.asarray(result['handle_geometry_proposal']['normal_xy']),0.]
    axis=np.asarray(result['binding']['handle_axis_world']);pivot=np.asarray(result['binding']['handle_pivot_world_m']);rotation=Gf.Rotation(Gf.Vec3d(*axis),20.)
    handle=UsdGeom.Xformable(stage.GetPrimAtPath(assembly['native_root']+'/door_handle'));handle.AddOrientOp().Set(Gf.Quatf(rotation.GetQuat()));cache=UsdGeom.XformCache();matrix=np.asarray(Gf.Matrix3d(rotation));maxerr=0.;fixederr=0.;side_vertices={-1:[],1:[]};fixed_faces=0;active_faces=0
    for row in assembly['copied_geometry']:
        if row['destination_prim'] not in initial:continue
        before=initial[row['destination_prim']];prim=stage.GetPrimAtPath(row['destination_prim']);points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get());xf=np.asarray(cache.GetLocalToWorldTransform(prim));after=points@xf[:3,:3]+xf[3,:3]
        if row['body']=='door_handle':
            expected=(before-pivot)@matrix+pivot;active_faces+=len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get())
            side=row.get('partition_side',1 if float(np.mean((before-pivot)@normal))>=0 else -1)
            side_vertices[side].append(before)
        else:
            expected=before;fixederr=max(fixederr,float(abs(after-before).max()));fixed_faces+=len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get())
        maxerr=max(maxerr,float(abs(after-expected).max()))
    drops={};normal=np.r_[np.asarray(result['handle_geometry_proposal']['normal_xy']),0.];tangent=np.cross([0,0,1],normal)
    for side,clouds in side_vertices.items():
        if not clouds:continue
        p=np.concatenate(clouds);offset=(p-pivot)@tangent;tip=p[np.argmax(abs(offset))];after=(tip-pivot)@matrix+pivot;drops[str(side)]=float(after[2]-tip[2])
    if maxerr>1e-6 or fixederr>1e-9 or len(drops)!=len(result['handle_geometry_proposal'].get('available_handle_sides',[-1,1])) or max(drops.values())>=-.001:raise ValueError('partition_motion_or_press_direction_failed:'+result['asset_id'])
    return dict(asset_id=result['asset_id'],label=result['label'],category=category,status='passed',partitioned_meshes=initial_audit['partitioned_source_meshes_verified'],max_motion_error_m=maxerr,max_fixed_geometry_displacement_m=fixederr,angle_deg=20.,free_end_height_changes_m=drops,opposed_root_center_difference_m=result['handle_geometry_proposal']['shaft_coaxial_error_m'],fixed_faces=fixed_faces,active_faces=active_faces)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--baseline',type=Path,default=Path('datasets/auto_open/vlnverse/mechanism_candidates_1232_20261110_separate_handles'));p.add_argument('--workers',type=int,default=4);p.add_argument('--all-candidates',action='store_true');a=p.parse_args()
    entries=json.loads((a.output/'summary.json').read_text())['results'];by={r['asset_id']:r for r in entries}
    if a.all_candidates:
        targets={r['asset_id']:'all_generated_candidates' for r in entries if r['status']=='articulation_candidate_generated'}
        oldset=set()
    else:
        baseline=json.loads((a.baseline/'unresolved_handles.json').read_text());targets={r['asset_id']:r['review']['category'] for r in baseline if r['review']['category'] in ('paired_handles_share_one_mesh','separate_lever_mesh_axis_not_resolved')};assert len(targets)==99
        old=json.loads((a.baseline/'summary.json').read_text())['results'];oldset={r['asset_id'] for r in old if r['status']=='articulation_candidate_generated'}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:rows=list(pool.map(audit_one,[(by[k]['result_path'],v) for k,v in targets.items()]))
    newset={r['asset_id'] for r in entries if r['status']=='articulation_candidate_generated'}
    if not a.all_candidates:assert not oldset-newset and newset-oldset==set(targets)
    report=dict(attempted=len(rows),passed=len(rows),original_candidates_preserved=len(oldset),new_candidates_exactly_target_set=(newset-oldset==set(targets)),all_candidates_mode=a.all_candidates,prior_candidates_no_longer_generated=sorted(oldset-newset),max_motion_error_m=max(r['max_motion_error_m'] for r in rows),max_fixed_geometry_displacement_m=max(r['max_fixed_geometry_displacement_m'] for r in rows),max_opposed_root_center_difference_m=max(r['opposed_root_center_difference_m'] for r in rows),source_root_mismatch_over_1mm=[r['asset_id'] for r in rows if r['opposed_root_center_difference_m']>.001],physics_executed=False,results=rows)
    (a.output/'internal_handle_motion_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))


if __name__=='__main__':main()
