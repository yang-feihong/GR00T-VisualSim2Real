"""Record authored motion metadata and intrinsic frame sweeps for every asset."""
import argparse
import json
from pathlib import Path

from gr00t.rl.vlnverse_doors.dimensions import activate_descendants
from gr00t.rl.vlnverse_doors.frame_sweep import probe_checkpoint


def authored_motion_evidence(stage,path):
    from pxr import Usd,UsdPhysics
    root=stage.GetPrimAtPath(path)
    if not root:return dict(source_joints=[],status='missing_source_prim')
    changed=activate_descendants(stage,root)
    try:
        joints=[];markers=[]
        for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdPhysics.Joint):
                joint=UsdPhysics.Joint(prim)
                attrs={name:prim.GetAttribute(name).Get() for name in ('physics:axis','physics:lowerLimit','physics:upperLimit') if prim.HasAttribute(name)}
                joints.append(dict(path=str(prim.GetPath()),type=prim.GetTypeName(),attributes=attrs,
                    body0=[str(p) for p in joint.GetBody0Rel().GetTargets()],body1=[str(p) for p in joint.GetBody1Rel().GetTargets()]))
            elif prim.GetName().startswith('physics_constraint_'):
                markers.append(dict(path=str(prim.GetPath()),type=prim.GetTypeName(),
                    applied_schemas=list(prim.GetAppliedSchemas()),
                    attribute_names=[a.GetName() for a in prim.GetAuthoredAttributes()]))
        return dict(source_joints=joints,constraint_markers=markers,
                    status='authored_joints_found' if joints else 'no_authored_usd_physics_joints')
    finally:
        for changed_path in reversed(changed):stage.GetPrimAtPath(changed_path).SetActive(False)


def main():
    from pxr import Usd
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('datasets/auto_open/vlnverse/source_geometry_v1'))
    parser.add_argument('--output',type=Path,default=Path('datasets/auto_open/vlnverse/frame_motion_evidence'))
    parser.add_argument('--workers',type=int,default=1);parser.add_argument('--rank',type=int,default=0)
    parser.add_argument('--scene')
    args=parser.parse_args()
    if not 0<=args.rank<args.workers:parser.error('invalid rank/workers')
    files=sorted(args.root.glob('*/manifest.json'))
    if args.scene:files=[f for f in files if f.parent.name==args.scene]
    args.output.mkdir(parents=True,exist_ok=True)
    for manifest in files[args.rank::args.workers]:
        data=json.loads(manifest.read_text());records=data['assets'];rows=[]
        # Scope-only records do not duplicate source_usd; the source inventory
        # is authoritative for all assets, including those without geometry.
        inventory_path=Path('datasets/auto_open/vlnverse/all_assets_v2/scenes')/(data['scene_id']+'.json')
        inventory=json.loads(inventory_path.read_text())['assets']
        source=Usd.Stage.Open(inventory[0]['source_usd']) if inventory else None
        if source:source.SetEditTarget(source.GetSessionLayer())
        folder=args.output/data['scene_id'];folder.mkdir(exist_ok=True)
        for record in records:
            row=dict(asset_id=record['asset_id'],source_prim=record['source_prim'],
                     structure_status=record['structure']['scope_status'])
            try:
                row['authored_motion_evidence']=authored_motion_evidence(source,record['source_prim'])
                if record['structure']['scope_status']=='single_leaf':
                    row['frame_probe']=probe_checkpoint(Usd.Stage.Open(record['geometry_usd']),record)
                else:
                    row['frame_probe']=dict(status=record['structure']['scope_status'],source_opening_direction_verified=False)
            except Exception as error:
                row['probe_error']=dict(type=type(error).__name__,message=str(error))
            (folder/(record['asset_id'].split(':')[1]+'.json')).write_text(json.dumps(row,indent=2)+'\n')
            rows.append({k:v for k,v in row.items() if k!='frame_probe'}|dict(frame_probe_status=row.get('frame_probe',{}).get('status','probe_error')))
        (folder/'manifest.json').write_text(json.dumps(dict(scene_id=data['scene_id'],assets=rows),indent=2)+'\n')
        print(data['scene_id'],'assets',len(rows),flush=True)


if __name__=='__main__':main()
