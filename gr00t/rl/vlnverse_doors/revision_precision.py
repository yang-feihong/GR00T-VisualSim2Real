"""Center a new collision child when source-coordinate float32 loses 1um."""
import hashlib
from pathlib import Path

import numpy as np


def write_collision_precise(stage,prim,triangles):
    from .clearance_revision import write_collision,ROUNDTRIP_M
    try:
        return write_collision(stage,prim,triangles)
    except ValueError as error:
        if not str(error).startswith('Collision float32 roundtrip exceeds 1um:'):
            raise
        original_error=error
    from pxr import Gf,UsdGeom,UsdPhysics,Vt
    source_path=str(prim.GetPath())
    if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility()==UsdGeom.Tokens.invisible:
        raise ValueError('Invisible collider needs an explicit precision adapter: '+source_path) from original_error
    path=source_path+'/__CollisionSimplified1mm'
    child=stage.GetPrimAtPath(path)
    if not child or UsdGeom.Mesh(child).GetPointsAttr().HasAuthoredValueOpinion():
        raise ValueError('Precision fallback can only finish its newly-created child: '+path)
    world=np.asarray(triangles).reshape(-1,3)
    origin=(world.min(0)+world.max(0))/2
    parent=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    inverse=np.linalg.inv(parent[:3,:3])
    local_origin=(origin-parent[3,:3])@inverse
    points=((world-origin)@inverse).astype(np.float32)
    transform=Gf.Matrix4d(1.).SetTranslate(Gf.Vec3d(*local_origin.tolist()))
    UsdGeom.Xformable(child).MakeMatrixXform().Set(transform)
    matrix=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(child))
    actual=points.astype(float)@matrix[:3,:3]+matrix[3,:3]
    error=float(np.linalg.norm(actual-world,axis=1).max(initial=0.))
    if error>ROUNDTRIP_M:
        raise ValueError('Centered collider still exceeds 1um: '+path+': '+str(error))
    mesh=UsdGeom.Mesh(child)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles),3,np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(points),dtype=np.int32)))
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.array([points.min(0),points.max(0)])))
    mesh.CreateSubdivisionSchemeAttr('none')
    UsdPhysics.CollisionAPI.Apply(child).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr('none')
    return dict(source=source_path,collision=path,replaced_invisible_geometry=False,
        maximum_roundtrip_error_m=error,precision_export='centered_local_points_double_translation_v1',
        precision_export_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
