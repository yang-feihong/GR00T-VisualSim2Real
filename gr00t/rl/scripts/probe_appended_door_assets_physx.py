"""Actual PhysX cooking/ray probes on the exact appended pilot USD layers."""
import argparse
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--release',type=Path,required=True)
parser.add_argument('--scenes',nargs='+',default=['kujiale_0063','kujiale_0011'])
args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RayTracedLighting'})
import hashlib
import json
import math
import numpy as np
import omni.usd
import omni.physx
from pxr import Gf,Usd,UsdGeom,UsdPhysics
from gr00t.rl.vlnverse_doors.revision_kinematic_scope import protected_for_clearance as protected_collider
from gr00t.rl.vlnverse_doors.initial_clearance import clip_polygon
from gr00t.rl.vlnverse_doors.revision_backend.analyze_angles import triangles,enabled


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_hit(hit):
    return {key:list(value) if hasattr(value,'__len__') and not isinstance(value,str) else value
            for key,value in dict(hit).items()}


checks=[]
try:
    context=omni.usd.get_context()
    for scene_id in args.scenes:
        directory=args.release/scene_id
        receipt=json.loads((directory/'clearance_status.json').read_text())
        angles=json.loads((directory/'angle_status.json').read_text())
        canonical=directory/'canonical.usdc'
        original=Usd.Stage.Open(receipt['scene_source'])
        probes=[]
        for edit in sorted(receipt['edits'],key=lambda item:item.get('scope')!='fixed_kinematic_background'):
            if not edit['collision']:
                continue
            source=original.GetPrimAtPath(edit['source'])
            before=triangles(source,UsdGeom.XformCache())
            found=None
            for envelope in receipt['envelopes']:
                basis=np.asarray(envelope['basis'])
                lo,hi=np.asarray(envelope['cut_low']),np.asarray(envelope['cut_high'])
                local=before@basis.T
                near=(local.max(1)>=lo).all(1)&(local.min(1)<=hi).all(1)
                for tri in local[near]:
                    poly=tri
                    for axis in range(3):
                        poly=clip_polygon(poly,axis,lo[axis]+.001,True)
                        poly=clip_polygon(poly,axis,hi[axis]-.001,False)
                    if len(poly)<3:
                        continue
                    center=poly.mean(0)@basis
                    normal=np.cross(tri[1]-tri[0],tri[2]-tri[0])@basis
                    length=np.linalg.norm(normal)
                    if length>1e-12:
                        found=(center,normal/length)
                        break
                if found:
                    break
            if found:
                probes.append((edit,found))
            if len(probes)>=4:
                break
        if len(probes)<2:
            raise ValueError('Insufficient interior removed-surface probes')
        context.open_stage(str(canonical))
        stage=context.get_stage()
        input_dependencies={layer.realPath:sha(layer.realPath) for layer in stage.GetUsedLayers()
                            if layer.realPath and Path(layer.realPath).is_file()}
        stage.SetEditTarget(stage.GetSessionLayer())
        from gr00t.rl.simulator.isaacsim.scene_physics import (
            normalize_nested_kinematic_bodies,disable_zero_area_triangle_colliders)
        ownership_repairs=normalize_nested_kinematic_bodies(stage,[('/Root',str(canonical))])
        zero_area_repairs=disable_zero_area_triangle_colliders(stage,[('/Root',str(canonical))])
        disabled=0
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Gprim) and enabled(prim) and protected_collider(prim):
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(False)
                disabled+=1
        if not any(prim.IsA(UsdPhysics.Scene) for prim in stage.Traverse()):
            physics_scene=UsdPhysics.Scene.Define(stage,'/__RevisionProbePhysics')
            physics_scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
            physics_scene.CreateGravityMagnitudeAttr(9.81)
        interface=omni.physx.get_physx_interface()
        interface.start_simulation()
        for step in range(3):
            interface.update_simulation(1/120,step/120)
            interface.update_transformations(False,True,True,False)
        query=omni.physx.get_physx_scene_query_interface()
        rays=[]
        for edit,(removed,normal) in probes:
            cut_hit=query.raycast_closest(tuple(removed+.0002*normal),tuple(-normal),.0004)
            cut_pass=not cut_hit.get('hit')
            current=stage.GetPrimAtPath(edit['collision'])
            kept=triangles(current,UsdGeom.XformCache())
            areas=np.linalg.norm(np.cross(kept[:,1]-kept[:,0],kept[:,2]-kept[:,0]),axis=1)
            options=np.argsort(areas)[-20:][::-1]
            kept_pass=False;keep_hit={}
            for index in options:
                triangle=kept[index]
                center=triangle.mean(0)
                n=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0]);n/=np.linalg.norm(n)
                for sign in (1.,-1.):
                    keep_hit=query.raycast_closest(tuple(center+sign*.0005*n),tuple(-sign*n),.001)
                    if keep_hit.get('hit') and np.linalg.norm(np.asarray(keep_hit['position'])-center)<.0001:
                        kept_pass=True
                        break
                if kept_pass:
                    break
            rays.append(dict(source=edit['source'],collision=edit['collision'],
                removed_surface_point_m=removed.tolist(),removed_patch_no_static_hit=cut_pass,
                retained_patch_physx_hit=kept_pass,removed_hit=json_hit(cut_hit),retained_hit=json_hit(keep_hit)))
        interface.reset_simulation()
        limits=[]
        for row in angles['records']:
            root=stage.GetPrimAtPath('/Root'+row['scene_mechanism_path'])
            root.GetVariantSet('mechanismPhysics').SetVariantSelection('dynamic')
            joint=stage.GetPrimAtPath(str(root.GetPath())+root.GetCustomDataByKey('scene_hinge_joint_path'))
            limits.append(dict(asset_id=row['asset_id'],limit_deg=joint.GetAttribute('physics:upperLimit').Get(),
                passed=joint.IsActive() and abs(joint.GetAttribute('physics:upperLimit').Get()-row['max_open_angle_deg'])<1e-4))
            root.GetVariantSet('mechanismPhysics').SetVariantSelection('static')
        if any(sha(path)!=digest for path,digest in input_dependencies.items()):
            raise ValueError('Composed scene dependency changed during PhysX probe: '+scene_id)
        checks.append(dict(scene_id=scene_id,canonical_sha256=sha(canonical),
            scene_dependencies=input_dependencies,
            clearance_sha256=sha(directory/'clearance.usda'),limits_sha256=sha(directory/'limits.usda'),
            moving_colliders_disabled_for_static_probe_only=disabled,rays=rays,limits=limits,
            maintained_runtime_ownership_repairs=ownership_repairs,
            maintained_runtime_zero_area_repairs=zero_area_repairs,
            passed=all(r['removed_patch_no_static_hit'] and r['retained_patch_physx_hit'] for r in rays)
                   and all(r['passed'] for r in limits)))
        print('PHYSX_SCENE',scene_id,checks[-1]['passed'],flush=True)
    result=dict(passed=all(c['passed'] for c in checks),checks=checks,
        scope='Actual PhysX cooking and retained/removed static-surface ray probes on appended pilot USD; dynamic-variant hinge limit readback; no robot task-success claim')
    (args.release/'physx_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
finally:
    app.close()
assert result['passed'],result
