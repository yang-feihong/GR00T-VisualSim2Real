"""Batch the source-preserving unlocked-hinge gate over the entire asset inventory."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def build_one(item):
    from pxr import Usd
    from gr00t.rl.vlnverse_doors.native_hinge import build_hinge_probe
    from gr00t.rl.vlnverse_doors.native_articulation import audit_native_initial_geometry
    asset,path,motion_path,folder=item
    output=Path(folder);output.mkdir(parents=True,exist_ok=True)
    result=dict(asset_id=asset['asset_id'],source_prim=asset['source_prim'],
        source_checkpoint=str(path),frame_evidence=str(motion_path),asset_rejected=False)
    record=json.loads(Path(path).read_text());structure=record['structure']['scope_status']
    if structure!='single_leaf':result['status']=structure
    else:
        frame=json.loads(Path(motion_path).read_text()).get('frame_probe',{})
        signs=[int(sign) for sign,r in frame.get('signs',{}).items() if not r['sampled_angles_with_increased_solid_overlap']]
        if frame.get('status')!='one_direction_has_sampled_frame_interference' or len(signs)!=1:
            result.update(status='pending_intrinsic_opening_direction_review',frame_probe_status=frame.get('status'))
        elif any(r['role']=='unassigned_auxiliary' for r in record['meshes']+record.get('nonmesh_geometry',[])):
            result.update(status='pending_auxiliary_body_ownership',
                auxiliary_source_paths=[r.get('source_prim',r.get('path')) for r in record['meshes']+record.get('nonmesh_geometry',[]) if r['role']=='unassigned_auxiliary'])
        else:
            try:
                stage=Usd.Stage.CreateInMemory();result.update(build_hinge_probe(stage,record,signs[0]))
                usd=output/(asset['asset_id'].split(':')[1]+'.usdc');stage.GetRootLayer().Export(str(usd))
                saved=Usd.Stage.Open(str(usd));result['saved_geometry_audit']=audit_native_initial_geometry(saved,result['copied_geometry'])
                result['generated_usd']=str(usd)
            except Exception as error:result.update(status='assembly_error_needs_review',error=repr(error))
    (output/(asset['asset_id'].split(':')[1]+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    return dict(asset_id=result['asset_id'],status=result['status'],result_path=str(output/(asset['asset_id'].split(':')[1]+'.json')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse'))
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();root=args.root;items=[];results=[]
    scope=json.loads((root/'all_assets_v2/single_leaf_scope.json').read_text())['assets']
    output=root/'batch_hinge_probes';output.mkdir(exist_ok=True)
    for asset in scope:
        scene,name=asset['asset_id'].split(':');checkpoint=root/'source_geometry_v1'/scene/(name+'.json')
        if checkpoint.exists():items.append((asset,str(checkpoint),str(root/'frame_motion_evidence'/scene/(name+'.json')),str(output/scene)))
        else:
            folder=output/scene;folder.mkdir(exist_ok=True)
            result=dict(asset_id=asset['asset_id'],status=asset['scope_status'],source_prim=asset['source_prim'],
                source_evidence=asset.get('evidence'),asset_rejected=False)
            path=folder/(name+'.json');path.write_text(json.dumps(result,indent=2)+'\n')
            results.append(dict(asset_id=asset['asset_id'],status=result['status'],result_path=str(path)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(build_one,items):
            results.append(result)
            if len(results)%50==0:
                progress=dict(processed=len(results),total=len(scope),counts=dict(Counter(r['status'] for r in results)))
                (output/'progress.json').write_text(json.dumps(progress,indent=2)+'\n');print(json.dumps(progress),flush=True)
    summary=dict(assets=len(scope),processed=len(results),status_counts=dict(Counter(r['status'] for r in results)),
        gate='source_geometry_preserving_unlatched_hinge_assembly',robot_workflow_changed=False,
        handle_latch_complete=False,physics_validation_complete=False,complete_objective=False,results=results)
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)


if __name__=='__main__':main()
