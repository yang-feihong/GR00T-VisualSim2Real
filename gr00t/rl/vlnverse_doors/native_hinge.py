"""Batch source-CAD hinge probes, independent of robot grasping and reachability.

This gate checks an unlocked original leaf against its original frame. Hardware
stays on the original leaf; handle/latch articulation remains a separate gate.
Probe limits are disclosed test limits, not recovered original maximum angles.
"""
import math
import numpy as np
from .source_geometry import copy_mesh_geometry,mesh_digest
from .native_articulation import audit_native_initial_geometry


def build_hinge_probe(stage,record,sign,limit_deg=12.,path='/World/NativeDoor'):
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    if sign not in (-1,1):raise ValueError('A source-evidence probe direction is required')
    if record['structure']['scope_status']!='single_leaf':raise ValueError('Source leaf structure still needs review')
    rows=list(record['meshes'])+[dict(m,source_prim=m['path']) for m in record.get('nonmesh_geometry',[])]
    unknown=[m['source_prim'] for m in rows if m['role'] not in ('moving_leaf_including_hardware','stationary_frame')]
    if unknown:raise ValueError('Original auxiliary body ownership needs review: '+str(unknown))
    hinge=np.array(record['hinge_markers'][0]['world_position_m'])
    root=UsdGeom.Xform.Define(stage,path);root.AddTranslateOp().Set(Gf.Vec3d(*hinge))
    for name in ('root','door_panel','source_frame'):UsdGeom.Xform.Define(stage,path+'/'+name)
    for name,mass in (('root',.001),('door_panel',85.)):
        prim=stage.GetPrimAtPath(path+'/'+name)
        UsdPhysics.RigidBodyAPI.Apply(prim);UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(path+'/root'))
    fixed=UsdPhysics.FixedJoint.Define(stage,path+'/root/world_fixed_joint')
    fixed.CreateBody1Rel().SetTargets([path+'/root']);fixed.CreateLocalPos0Attr().Set(Gf.Vec3f(*hinge))
    joint=UsdPhysics.RevoluteJoint.Define(stage,path+'/root/hinge_joint')
    joint.CreateBody0Rel().SetTargets([path+'/root']);joint.CreateBody1Rel().SetTargets([path+'/door_panel'])
    joint.CreateAxisAttr('Z');joint.CreateLowerLimitAttr(0.);joint.CreateUpperLimitAttr(float(limit_deg))
    if sign<0:
        rotation=Gf.Quatf(Gf.Rotation(Gf.Vec3d(1,0,0),180).GetQuat())
        joint.CreateLocalRot0Attr().Set(rotation);joint.CreateLocalRot1Attr().Set(rotation)
    joint.CreateCollisionEnabledAttr(False)
    source=Usd.Stage.Open(record['geometry_usd']);source_cache=UsdGeom.XformCache()
    copied=[];exemptions=[]
    for i,row in enumerate(rows):
        original=source.GetPrimAtPath(row['destination_prim'])
        body='door_panel' if row['role']=='moving_leaf_including_hardware' else 'source_frame'
        target=stage.DefinePrim(path+'/'+body+'/native_cad/source_%04d'%i,original.GetTypeName())
        copy_mesh_geometry(original,target)
        world=source_cache.GetLocalToWorldTransform(original)
        parent=UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path+'/'+body))
        UsdGeom.Xformable(target).AddTransformOp().Set(world*parent.GetInverse())
        UsdGeom.Imageable(target).CreateVisibilityAttr('inherited')
        collision=UsdPhysics.CollisionAPI.Apply(target);collision.CreateCollisionEnabledAttr(True)
        if original.IsA(UsdGeom.Mesh):
            UsdPhysics.MeshCollisionAPI.Apply(target).CreateApproximationAttr('convexDecomposition' if body=='door_panel' else 'none')
            points=np.array(UsdGeom.Mesh(original).GetPointsAttr().Get(),dtype=float)
            matrix=np.array(world);points=points@matrix[:3,:3]+matrix[3,:3]
            if len(points) and np.linalg.norm(points[:,:2]-hinge[:2],axis=-1).max()<.025:
                collision.CreateCollisionEnabledAttr(False);exemptions.append(row['source_prim'])
        copied.append(dict(source_prim=row['source_prim'],destination_prim=str(target.GetPath()),body=body,
            geometry_sha256=mesh_digest(original),source_world_transform=np.array(world).tolist()))
    return dict(asset_id=record['asset_id'],status='generated_unlatched_hinge_probe',native_root=path,
        hinge_joint=str(joint.GetPath()),probe_opening_world_z_sign=sign,probe_limit_deg=limit_deg,
        copied_geometry=copied,initial_geometry_audit=audit_native_initial_geometry(stage,copied),
        hinge_contact_exemptions=exemptions,original_opening_direction_verified=False,
        original_maximum_angle_verified=False,handle_latch_gate='not_part_of_this_hinge_probe',
        robot_workflow_changed=False,physics_probe_passed=False,complete_adaptation_verified=False)
