"""Measure original CAD for the controller; generated guides are ignored."""
import numpy as np


def native_mesh_points(stage,door_path,role,relative_to=None):
    from pxr import Usd,UsdGeom
    root=stage.GetPrimAtPath(door_path)
    if root.GetCustomDataByKey('native_cad_mode')!='complete_source_cad_v1':return None
    cache=UsdGeom.XformCache();clouds=[];paths=[]
    inverse=cache.GetLocalToWorldTransform(stage.GetPrimAtPath(relative_to)).GetInverse() if relative_to else None
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh) or prim.GetCustomDataByKey('native_cad_role')!=role:continue
        xf=cache.GetLocalToWorldTransform(prim)
        if inverse is not None:xf=xf*inverse
        matrix=np.asarray(xf);points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
        clouds.append(points@matrix[:3,:3]+matrix[3,:3]);paths.append(str(prim.GetPath()))
    if not clouds:raise ValueError('missing_native_cad_measurement_role:'+role)
    return clouds,paths


def native_handle_measurements(stage,door_path,robot_side):
    measured=native_mesh_points(stage,door_path,'handle',door_path+'/door_handle')
    if measured is None:return None
    clouds,paths=measured
    sign=1. if robot_side=='positive_x' else -1.
    selected=[(cloud,path) for cloud,path in zip(clouds,paths) if float(cloud[:,0].mean())*sign>0]
    if not selected:raise ValueError('source_has_no_native_handle_geometry_on_requested_face')
    points=np.concatenate([cloud for cloud,path in selected])
    low=points.min(0);high=points.max(0);center=(low+high)/2
    radius=float((high[2]-low[2])/2)
    half_length=float((high[1]-low[1])/2-radius)
    if radius<=0 or half_length<=0 or abs(center[1])<1e-6:
        raise ValueError('native_lever_envelope_not_identified')
    return dict(center_local=center.astype(np.float32),radius=radius,half_length=half_length,
                axis_local=np.array([0.,1.,0.],dtype=np.float32),
                free_axis_local=np.array([0.,float(np.sign(center[1])),0.],dtype=np.float32),
                source_mesh_paths=[path for cloud,path in selected])
