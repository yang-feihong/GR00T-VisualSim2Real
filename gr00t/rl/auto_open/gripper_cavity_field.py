"""Cached aperture/X/Z field of the reviewed two-jaw internal exemption.

Only soft path costs consume this field. Cache preparation uses authored
collision geometry. Runtime work is a bounded lattice lookup, independent of
mesh face count, with no extra path samples or optimizer iterations.
"""
import hashlib
from pathlib import Path
import numpy as np
import torch
import warp as wp
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation
from gr00t.rl.auto_open import gripper_projected_cavity as definition
from gr00t.rl.auto_open.gripper_clearance_field import _atomic_npz

ANGLE_STEP = np.pi/180.


@wp.struct
class CavityField:
    values: wp.array3d(dtype=float)
    lower: wp.vec2
    step: float
    angle_step: float


@wp.func
def cavity_value(field: CavityField, p: wp.vec3, angle: float):
    # Negative revolute command opens this gripper. Values interpolate in
    # aperture and XZ; Y is intentionally absent (the exemption is extruded).
    u = wp.vec3(-angle/field.angle_step,
        (p[0]-field.lower[0])/field.step, (p[2]-field.lower[1])/field.step)
    result = float(-.03)
    if u[0]>=0. and u[0]<=float(field.values.shape[0]-1) and u[1]>=0. and u[1]<float(field.values.shape[1]-1) and u[2]>=0. and u[2]<float(field.values.shape[2]-1):
        a = wp.min(int(wp.floor(u[0])), field.values.shape[0]-2)
        x = int(wp.floor(u[1])); z = int(wp.floor(u[2]))
        t = u-wp.vec3(float(a),float(x),float(z))
        result=0.
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    w=wp.where(i==0,1.-t[0],t[0])*wp.where(j==0,1.-t[1],t[1])*wp.where(k==0,1.-t[2],t[2])
                    result+=w*field.values[a+i,x+j,z+k]
    return result


@wp.func
def cavity_gradient(field:CavityField, p:wp.vec3, angle:float):
    u = wp.vec3(-angle/field.angle_step,
        (p[0]-field.lower[0])/field.step, (p[2]-field.lower[1])/field.step)
    gradient=wp.vec3(0.)
    if u[0]>=0. and u[0]<=float(field.values.shape[0]-1) and u[1]>=0. and u[1]<float(field.values.shape[1]-1) and u[2]>=0. and u[2]<float(field.values.shape[2]-1):
        a=wp.min(int(wp.floor(u[0])),field.values.shape[0]-2)
        x=int(wp.floor(u[1]));z=int(wp.floor(u[2]))
        t=u-wp.vec3(float(a),float(x),float(z))
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    v=field.values[a+i,x+j,z+k]
                    wa=wp.where(i==0,1.-t[0],t[0])
                    wx=wp.where(j==0,1.-t[1],t[1])
                    wz=wp.where(k==0,1.-t[2],t[2])
                    gradient[0]+=v*wa*wp.where(j==0,-1.,1.)*wz/field.step
                    gradient[1]+=v*wa*wx*wp.where(k==0,-1.,1.)/field.step
                    gradient[2]-=v*wp.where(i==0,-1.,1.)*wx*wz/field.angle_step
    return gradient


def cavity_field(model, *, progress=None):
    if hasattr(model, '_projected_cavity_field'):
        return model._projected_cavity_field
    from gr00t.rl.apps.runtime_cache import derived_cache_directory
    fixed=[p.detach().cpu().numpy() for p in model.fixed_parts]
    moving=[p.detach().cpu().numpy() for p in model.moving_parts]
    pivot=model.pivot.detach().cpu().numpy()
    q=model.moving_q.detach().cpu().numpy()
    axis=model.axis.detach().cpu().numpy()
    key=hashlib.sha256(b'projected-cavity-cache-v1'+Path(definition.__file__).read_bytes()+repr((ANGLE_STEP,definition.STEP,definition.INNER_EXTRA,definition.SHAPE)).encode())
    for p in fixed+moving+[pivot,q,axis,np.array([model.reference_angle])]:
        key.update(p.tobytes())
    path=derived_cache_directory('gripper_projected_cavity')/(key.hexdigest()+'.npz')
    if not path.exists():
        values=[]
        base=Rotation.from_quat(q[[1,2,3,0]])
        for i in range(91):
            angle=-i*ANGLE_STEP
            turn=(base*Rotation.from_rotvec(axis*(angle-model.reference_angle))).as_matrix()
            mask=definition.protected_mask(fixed,moving,turn,pivot)
            # Distances refer to the union of the reviewed 1mm raster cells.
            inside=distance_transform_edt(mask)*definition.STEP-definition.STEP*.5
            outside=distance_transform_edt(~mask)*definition.STEP-definition.STEP*.5
            values.append(np.clip(np.where(mask,inside,-outside),-.03,.03).astype(np.float32))
            if progress:
                progress(i)
        _atomic_npz(path, values=np.stack(values),lower=definition.LOWER,step=definition.STEP,angle_step=ANGLE_STEP)
    with np.load(path) as data:
        field=CavityField()
        field.values=wp.array(data['values'],dtype=float,device=str(model.device))
        field.lower=wp.vec2(*data['lower']);field.step=float(data['step']);field.angle_step=float(data['angle_step'])
    model._projected_cavity_field=field
    return field
