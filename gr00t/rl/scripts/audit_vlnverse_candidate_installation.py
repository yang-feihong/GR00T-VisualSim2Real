"""Audit every candidate's CAD transfer; this is not a robot workflow test."""
import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from types import SimpleNamespace


def audit_one(entry):
    import numpy as np
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    from gr00t.rl.vlnverse_doors.native_install import load_native_binding,configure_native_asset,install_native_cad
    from gr00t.rl.vlnverse_doors.native_articulation import audit_native_initial_geometry
    try:
        candidate=json.loads(Path(entry['result_path']).read_text())
        checkpoint=json.loads(Path(candidate['source_checkpoint']).read_text())
        hinge=np.asarray(next(h['world_position_m'] for h in checkpoint['hinge_markers']
            if h['path']==candidate['source_structure']['hinge_marker']))
        pivot=np.asarray(candidate['binding']['handle_pivot_world_m'])
        normal=np.asarray(candidate['binding']['handle_axis_world'][:2]);normal/=np.linalg.norm(normal)
        tangent=np.array([-normal[1],normal[0]]);side='left' if (pivot-hinge)[:2]@tangent>0 else 'right'
        # An arbitrary rigid reference is sufficient to test lossless transfer.
        # These values are audit fixtures, never robot spawn/approach settings.
        record=dict(scene_id=candidate['scene_id'],source_prim=candidate['source_prim'],
            native_candidate_result=entry['result_path'],normal_xy=normal.tolist(),center=hinge.tolist(),
            hinge_side=side,door_width_m=float(2*abs((pivot-hinge)[:2]@tangent)),
            opening_world_z_sign=candidate['binding']['opening_world_z_sign'],
            yaw_rad=math.atan2(normal[1],normal[0]),
            source_leaf_body_prims=[r['source_prim'] for r in candidate['assembly']['copied_geometry'] if r['body']=='door_panel'])
        if 'catalog_record' in entry:
            record=entry['catalog_record'].copy()
        binding,source=load_native_binding(record);asset=SimpleNamespace()
        configure_native_asset(asset,record,binding,source)
        stage=Usd.Stage.CreateInMemory();environment=UsdGeom.Xform.Define(stage,'/Environment')
        env_matrix=Gf.Matrix4d(1.)
        if entry.get('translated_environment'):
            env_matrix.SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),37.))
            env_matrix.SetTranslateOnly(Gf.Vec3d(-1160.,-240.,.1))
        environment.AddTransformOp().Set(env_matrix)
        path='/Environment/Installed';root=UsdGeom.Xform.Define(stage,path)
        UsdGeom.Xform.Define(stage,path+'/door_panel')
        UsdGeom.Xform.Define(stage,path+'/door_handle').AddTranslateOp().Set(Gf.Vec3d(*asset.fitted_handle_local_m))
        joint=UsdPhysics.RevoluteJoint.Define(stage,path+'/door_panel/handle_joint')
        joint.CreateBody0Rel().SetTargets([path+'/door_panel'])
        joint.CreateBody1Rel().SetTargets([path+'/door_handle'])
        rows=install_native_cad(stage,path,asset.native_geometry_binding)
        matrix=Gf.Matrix4d(1.);matrix.SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),math.degrees(record['yaw_rad'])))
        matrix.SetTranslateOnly(Gf.Vec3d(*record['center']));root.AddTransformOp().Set(matrix)
        for row in rows:
            row['source_world_transform']=np.asarray(Gf.Matrix4d(*np.asarray(row['source_world_transform']).reshape(-1).tolist())*env_matrix).tolist()
        audit=audit_native_initial_geometry(stage,rows)
        for body,rotation in ((path+'/door_panel',joint.GetLocalRot0Attr().Get()),
                              (path+'/door_handle',joint.GetLocalRot1Attr().Get())):
            local=Gf.Rotation(Gf.Quatd(rotation)).TransformDir(Gf.Vec3d(1,0,0))
            world=UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(body)).TransformDir(local)
            expected_axis=env_matrix.TransformDir(Gf.Vec3d(*binding['handle_axis_world']))
            if np.linalg.norm(np.asarray(world)-np.asarray(expected_axis))>1e-6:
                raise ValueError('native_press_axis_changed_in_runtime_transfer')
        if entry.get('catalog_record'):
            from gr00t.rl.vlnverse_doors.native_measurements import native_handle_measurements
            for side in ('positive_x','negative_x'):native_handle_measurements(stage,path,side)
        original=Usd.Stage.Open(candidate['generated_usd'])
        for row,parent in zip(rows,candidate['assembly']['copied_geometry']):
            prim=stage.GetPrimAtPath(row['destination_prim']);before=original.GetPrimAtPath(parent['destination_prim'])
            if prim.GetAttribute('physics:collisionEnabled').Get()!=before.GetAttribute('physics:collisionEnabled').Get():
                raise ValueError('installed_collision_enabled_mismatch')
            if prim.GetAttribute('physics:approximation').Get()!=before.GetAttribute('physics:approximation').Get():
                raise ValueError('installed_collision_backend_mismatch')
        return dict(asset_id=entry['asset_id'],status='geometry_transfer_verified',audit=audit)
    except Exception as error:
        return dict(asset_id=entry['asset_id'],status='geometry_transfer_failed',error=str(error),error_type=type(error).__name__)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--catalog',type=Path)
    p.add_argument('--translated-environment',action='store_true')
    p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    entries=json.loads((a.root/'summary.json').read_text())['results'];rows=[]
    if a.catalog:
        catalog={r['id']:r for r in json.loads(a.catalog.read_text())['doorways']}
        if set(catalog)!={e['asset_id'] for e in entries}:raise ValueError('runtime_catalog_scope_mismatch')
        entries=[dict(e,catalog_record=catalog[e['asset_id']]) for e in entries]
    entries=[dict(e,translated_environment=a.translated_environment) for e in entries]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(audit_one,e) for e in entries]):
            rows.append(future.result())
            if len(rows)%100==0:print('INSTALL_GEOMETRY_AUDITED',len(rows),len(entries),flush=True)
    summary=dict(target=len(entries),completed=len(rows),counts=dict(Counter(r['status'] for r in rows)),
        robot_workflow_validated=False,task_catalog_coverage_validated=bool(a.catalog),per_door_runtime_exceptions=False,
        results=sorted(rows,key=lambda r:r['asset_id']))
    name='runtime_catalog_geometry_audit.json' if a.catalog else 'candidate_installation_geometry_audit.json'
    if a.translated_environment:name=name.replace('.json','_translated_environment.json')
    (a.root/name).write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},indent=2))


if __name__=='__main__':main()
