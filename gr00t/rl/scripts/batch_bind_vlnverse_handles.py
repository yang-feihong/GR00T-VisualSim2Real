"""Batch original-handle geometry proposals and source-preserving mechanisms."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def bind_one(item):
    import numpy as np
    from pxr import Usd,UsdGeom
    from gr00t.rl.vlnverse_doors.handle_binding import infer_handle_binding
    from gr00t.rl.vlnverse_doors.native_articulation import build_native_articulation,audit_native_initial_geometry
    asset,root=item;root=Path(root);scene,name=asset['asset_id'].split(':');folder=root/'batch_handle_bindings'/scene;folder.mkdir(parents=True,exist_ok=True)
    destination=folder/(name+'.json');result=dict(asset_id=asset['asset_id'],source_prim=asset['source_prim'],asset_rejected=False,robot_workflow_changed=False)
    if asset['scope_status']!='single_leaf':result['status']=asset['scope_status']
    else:
        try:
            checkpoint=root/'source_geometry_v1'/scene/(name+'.json');record=json.loads(checkpoint.read_text())
            inventory=json.loads((root/'all_assets_v2/scenes'/(scene+'.json')).read_text())
            raw=next(r for r in inventory['assets'] if r['asset_id']==asset['asset_id'])
            group=next(g for g in raw['groups'] if g['path']==record['structure']['leaf_group'])
            stage=Usd.Stage.Open(record['geometry_usd']);cache=UsdGeom.XformCache();clouds=[];meshes=[]
            for row in record['meshes']:
                if row['role']!='moving_leaf_including_hardware':continue
                prim=stage.GetPrimAtPath(row['destination_prim']);points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
                xf=np.asarray(cache.GetLocalToWorldTransform(prim));clouds.append(points@xf[:3,:3]+xf[3,:3]);meshes.append(row)
            proposal=infer_handle_binding(clouds,group['principal_normal_xy'],record['hinge_markers'][0]['world_position_m'])
            result.update(proposal);result['source_checkpoint']=str(checkpoint)
            if proposal['status']=='geometry_binding_proposal':
                handle_sources=[meshes[i]['source_prim'] for i in proposal['handle_mesh_indices']]
                result['handle_mesh_source_prims']=handle_sources
                result['shaft_source_prims']=[meshes[i]['source_prim'] for i in proposal['shaft_pair']]
                motion=root/'frame_motion_evidence'/scene/(name+'.json');frame=json.loads(motion.read_text()).get('frame_probe',{})
                signs=[int(sign) for sign,data in frame.get('signs',{}).items() if not data['sampled_angles_with_increased_solid_overlap']]
                if frame.get('status')!='one_direction_has_sampled_frame_interference' or len(signs)!=1:
                    result['status']='handle_proposal_opening_direction_pending'
                else:
                    binding=dict(asset_id=asset['asset_id'],scene_id=scene,source_prim=asset['source_prim'],
                        opening_world_z_sign=signs[0],probe_joint_limit_deg=12.,opening_direction_evidence=str(motion),
                        handle_mesh_source_prims=handle_sources,handle_pivot_world_m=proposal['handle_pivot_world_m'],handle_axis_world=proposal['handle_axis_world'])
                    result['binding']=binding
                    if any(r['role']=='unassigned_auxiliary' for r in record['meshes']+record.get('nonmesh_geometry',[])):
                        result['status']='handle_proposal_auxiliary_ownership_pending'
                    else:
                        generated=Usd.Stage.CreateInMemory();probe=build_native_articulation(generated,record,binding)
                        usd=folder/(name+'.usdc');generated.GetRootLayer().Export(str(usd));saved=Usd.Stage.Open(str(usd))
                        result.update(status='source_preserving_mechanism_proposal_generated',generated_usd=str(usd),
                            saved_geometry_audit=audit_native_initial_geometry(saved,probe['copied_geometry']),assembly=probe,
                            original_opening_direction_verified=False,original_maximum_angle_verified=False,
                            complete_adaptation_verified=False)
        except Exception as error:result.update(status='binding_review_required',error=repr(error))
    destination.write_text(json.dumps(result,indent=2)+'\n')
    return dict(asset_id=asset['asset_id'],status=result['status'],result_path=str(destination))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse'));parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();scope=json.loads((args.root/'all_assets_v2/single_leaf_scope.json').read_text())['assets']
    output=args.root/'batch_handle_bindings';output.mkdir(exist_ok=True);rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(bind_one,[(r,str(args.root)) for r in scope]):
            rows.append(row)
            if len(rows)%50==0:
                progress=dict(processed=len(rows),total=len(scope),counts=dict(Counter(r['status'] for r in rows)))
                (output/'progress.json').write_text(json.dumps(progress,indent=2)+'\n');print(json.dumps(progress),flush=True)
    summary=dict(assets=len(scope),processed=len(rows),counts=dict(Counter(r['status'] for r in rows)),results=rows,
        robot_workflow_changed=False,proposals_are_not_authoritative_rigid_body_labels=True,complete_objective=False)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)


if __name__=='__main__':main()
