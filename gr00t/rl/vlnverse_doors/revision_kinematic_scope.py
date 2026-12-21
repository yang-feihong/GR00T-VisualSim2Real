"""Complete static scope for authored kinematic background collision owners.

Kinematic background furniture is fixed in the accepted closed-scene analysis.
It is not a freely dynamic object. This separate pass preserves the initial
staging receipt and records every scope correction without rerunning recovery.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys


def background_kinematic(prim):
    from pxr import UsdPhysics
    if '/InteractiveDoors/' in str(prim.GetPath()):
        return False
    owner=prim
    while owner:
        if owner.HasAPI(UsdPhysics.RigidBodyAPI):
            api=UsdPhysics.RigidBodyAPI(owner)
            if api.GetRigidBodyEnabledAttr().Get() is not False:
                return api.GetKinematicEnabledAttr().Get() is True
        owner=owner.GetParent()
    return False


def protected_for_clearance(prim):
    from .clearance_revision import protected_collider
    return protected_collider(prim) and not background_kinematic(prim)


def complete(job):
    release,scene,records=job
    release=Path(release)
    from pxr import Sdf,Usd,UsdGeom
    from .clearance_revision import subtract_union,verify_outside,verify_preserved
    from .revision_precision import write_collision_precise as write_collision
    from .revision_publication import sha,read,write
    location=Path(__file__).resolve().parent/'revision_backend'
    if str(location) not in sys.path:
        sys.path.insert(0,str(location))
    import analyze_angles as engine
    directory=release/scene
    status_path=directory/'kinematic_scope_status.json'
    receipt_path=directory/'clearance_status.json'
    receipt=read(receipt_path)
    canonical=directory/'canonical.usdc'
    if status_path.exists():
        cached=read(status_path)
        if (cached.get('scope_algorithm_sha256')==sha(__file__)
                and cached.get('scope_role_version')=='current_runtime_kinematic_ownership_v2'
                and cached['canonical_after_sha256']==sha(canonical)
                and all(sha(p)==v for p,v in receipt['output_sha256'].items())):
            return dict(scene_id=scene,status='verified',reused=True,changed_colliders=len(cached['edits']))
    original_receipt=directory/'clearance_status_before_kinematic_scope.json'
    if not original_receipt.exists():
        shutil.copy2(receipt_path,original_receipt)
    prior=read(status_path) if status_path.exists() else {}
    if prior:
        archive=directory/('kinematic_scope_status_'+prior['scope_algorithm_sha256'][:12]+'.json')
        if not archive.exists():shutil.copy2(status_path,archive)
    stage=Usd.Stage.Open(str(canonical))
    stage.SetEditTarget(stage.GetSessionLayer())
    from gr00t.rl.simulator.isaacsim.scene_physics import normalize_nested_kinematic_bodies
    ownership_repairs=normalize_nested_kinematic_bodies(stage,[('/Root',str(canonical))])
    transforms=UsdGeom.XformCache()
    original_sha=sha(canonical)
    pending=[];classified=[]
    for path in receipt['protected_collider_paths']:
        prim=stage.GetPrimAtPath(path)
        if not background_kinematic(prim):
            continue
        tri=engine.clean(engine.triangles(prim,transforms))
        output,operations=subtract_union(tri,receipt['envelopes'])
        classified.append(path)
        if operations:
            pending.append((path,output,operations,len(tri)))
        else:
            verify_outside(tri,receipt['envelopes'])
    edits=[]
    if pending:
        delta_path=directory/'background_kinematic_clearance.usda'
        layer=Sdf.Layer.FindOrOpen(str(delta_path)) if delta_path.exists() else Sdf.Layer.CreateNew(str(delta_path))
        layer.Save()
        root=stage.GetRootLayer()
        if str(delta_path) not in root.subLayerPaths:
            root.subLayerPaths.insert(1,str(delta_path))
        root.Save()
        stage.SetEditTarget(layer)
        for path,out,ops,count in pending:
            edit=write_collision(stage,stage.GetPrimAtPath(path),out)
            edit.update(operations=ops,input_triangles=count,output_triangles=len(out),
                        scope='fixed_kinematic_background')
            edits.append(edit)
        layer.Save()
        reopened=Usd.Stage.Open(str(canonical))
        for edit in edits:
            if edit['collision']:
                verify_outside(engine.triangles(reopened.GetPrimAtPath(edit['collision']),UsdGeom.XformCache()),
                               receipt['envelopes'])
        pristine=Usd.Stage.Open(receipt['scene_source'])
        # At this stage pilots may already carry an angle layer; only known
        # motion declarations and derived reset bounds may additionally differ.
        preservation=verify_preserved(pristine,reopened,receipt['edits']+edits,motion_metadata=True)
        receipt['edits']+=edits
        receipt['output_sha256'][str(delta_path)]=sha(delta_path)
        receipt['output_sha256'][str(canonical)]=sha(canonical)
        receipt['canonical_sha256']=sha(canonical)
        receipt['preservation_after_kinematic_scope']=preservation
    classified_set=set(classified)
    receipt['protected_collider_paths']=[path for path in receipt['protected_collider_paths'] if path not in classified_set]
    receipt['static_kinematic_colliders_verified']=receipt.get('static_kinematic_colliders_verified',0)+len(classified)
    receipt['kinematic_scope_completed']=True
    write(receipt_path,receipt)
    result=dict(scene_id=scene,status='verified',scope_algorithm_sha256=sha(__file__),
        scope_role_version='current_runtime_kinematic_ownership_v2',
        runtime_effective_ownership_repairs=ownership_repairs,
        canonical_before_sha256=original_sha,canonical_after_sha256=sha(canonical),
        kinematic_background_colliders_verified=receipt['static_kinematic_colliders_verified'],
        dynamic_and_mechanism_moving_bodies_remain_protected=True,
        classified_collider_paths=prior.get('classified_collider_paths',[])+classified,
        edits=prior.get('edits',[])+edits,
        original_staging_receipt=str(original_receipt))
    write(status_path,result)
    return dict(scene_id=scene,status='verified',changed_colliders=len(edits),
                kinematic_colliders_verified=len(classified))
