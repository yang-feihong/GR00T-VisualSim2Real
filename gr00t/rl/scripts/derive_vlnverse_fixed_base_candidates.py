"""Create fixed-base derivatives without re-inferring or changing accepted CAD."""
import argparse
import copy
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path


def derive_one(task):
    import numpy as np
    from pxr import Usd,UsdGeom,UsdPhysics
    from gr00t.rl.vlnverse_doors.native_articulation import configure_native_fixed_base
    from gr00t.rl.vlnverse_doors.source_geometry import mesh_digest
    entry,output=task;output=Path(output)
    source=Path(entry['result_path']);record=json.loads(source.read_text())
    original=Path(record['generated_usd']);before_hash=hashlib.sha256(original.read_bytes()).hexdigest()
    stage=Usd.Stage.Open(str(original));cache=UsdGeom.XformCache();geometry={}
    for row in record['assembly']['copied_geometry']:
        prim=stage.GetPrimAtPath(row['destination_prim'])
        geometry[row['destination_prim']]=(mesh_digest(prim),np.array(cache.GetLocalToWorldTransform(prim)),
            prim.GetAttribute('physics:collisionEnabled').Get(),prim.GetAttribute('physics:approximation').Get())
    # All edits go to a new anonymous layer, never to a source asset.
    layer=Usd.Stage.CreateInMemory();layer.GetRootLayer().TransferContent(stage.GetRootLayer())
    root=record['assembly']['native_root'];anchor=configure_native_fixed_base(layer,root)
    folder=output/record['scene_id'];folder.mkdir(parents=True,exist_ok=True)
    name=record['asset_id'].split(':')[1];usd=folder/(name+'.usdc')
    layer.GetRootLayer().Export(str(usd));saved=Usd.Stage.Open(str(usd));saved_cache=UsdGeom.XformCache()
    max_error=0.
    for path,(digest,transform,enabled,backend) in geometry.items():
        prim=saved.GetPrimAtPath(path)
        if mesh_digest(prim)!=digest:raise ValueError('fixed_base_revision_changed_mesh:'+path)
        max_error=max(max_error,float(np.abs(np.asarray(saved_cache.GetLocalToWorldTransform(prim))-transform).max()))
        if prim.GetAttribute('physics:collisionEnabled').Get()!=enabled or prim.GetAttribute('physics:approximation').Get()!=backend:
            raise ValueError('fixed_base_revision_changed_collision:'+path)
    if max_error>1e-12:raise ValueError('fixed_base_revision_changed_mesh_placement')
    if hashlib.sha256(original.read_bytes()).hexdigest()!=before_hash:raise ValueError('source_candidate_was_modified')
    result=copy.deepcopy(record);result['generated_usd']=str(usd);result['assembly'].update(anchor)
    result.update(physics_executed=False,physical_validation_complete=False,complete_adaptation_verified=False,
        fixed_base_revision=dict(parent_candidate=str(source),parent_usd=str(original),parent_usd_sha256=before_hash,
            fixed_joint_articulation_root=True,geometry_unchanged=True,collision_unchanged=True,
            max_world_transform_error=max_error,mesh_count=len(geometry),source_file_unchanged=True,
            runtime_registry_modified=False,robot_workflow_changed=False))
    dest=folder/(name+'.json');dest.write_text(json.dumps(result,indent=2)+'\n')
    return dict(asset_id=record['asset_id'],scene_id=record['scene_id'],label=record['label'],
        status='articulation_candidate_generated',result_path=str(dest),difficulty=None)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--revisions',type=Path,help='Previously authorized geometric revisions override their parent candidates')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    entries=json.loads((a.root/'summary.json').read_text())['results'];selected={e['asset_id']:e for e in entries}
    if a.revisions:
        for e in json.loads((a.revisions/'summary.json').read_text())['results']:
            if e['asset_id'] not in selected:raise ValueError('revision_outside_selected_scope')
            selected[e['asset_id']]=e
    entries=[selected[e['asset_id']] for e in entries]
    if any(e['status']!='articulation_candidate_generated' for e in entries):raise ValueError('unresolved_input_candidate')
    results=[]
    def save(final=False):
        data=dict(target=len(entries),attempted=len(results),requested=len(entries),generation_complete=final,
            counts=dict(articulation_candidate_generated=len(results)),physics_executed=False,
            all_source_meshes_and_placements_preserved=True,runtime_registry_modified=False,
            robot_workflow_changed=False,articulation_fixed_base=True,
            parent_bank=str(a.root),authorized_geometric_revisions=str(a.revisions) if a.revisions else None,
            results=sorted(results,key=lambda r:r['asset_id']))
        dest=a.output/('summary.json' if final else 'progress.json');dest.write_text(json.dumps(data,indent=2)+'\n')
        print('FIXED_BASE_DERIVED',len(results),len(entries),flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(derive_one,(e,str(a.output))) for e in entries]):
            results.append(future.result())
            if len(results)%50==0:save()
    save(True)


if __name__=='__main__':main()
