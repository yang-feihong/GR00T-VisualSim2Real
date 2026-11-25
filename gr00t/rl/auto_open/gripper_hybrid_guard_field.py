"""One spatial address; shared local certificates are regular indexed data.

The obstacle union is unchanged. Verification takes the stronger of two sound
complete-patch bounds. Optimization uses the sampled signed distance and its
ascent direction, rather than treating a proof's conservatism as penetration.
"""
import numpy as np
import warp as wp
from gr00t.rl.auto_open.gripper_patch_cover import encode_normal,normal_from_code
from gr00t.rl.auto_open.gripper_support_field import packed_cell_data
from gr00t.rl.auto_open.gripper_poly_guard_field import packed_poly_data

ConfigWords=wp.types.vector(length=2,dtype=wp.uint64)


@wp.struct
class HybridGuardField:
    cells:wp.array3d(dtype=wp.uint64)
    configurations:wp.array(dtype=ConfigWords)
    lower:wp.vec3
    step:float
    cap:float


def hybrid_guard_words(original_cells,poly_cells,nearest):
    original=np.asarray(original_cells,np.uint64);poly=np.asarray(poly_cells,np.uint64)
    near=np.asarray(nearest,np.float64);active=abs(near)<=.006
    keys=np.stack((original[active]>>np.uint64(16),poly[active]),-1)
    unique,inverse=np.unique(keys,axis=0,return_inverse=True)
    if len(unique)>=16777215:raise ValueError('Configuration index overflows its 24-bit slot')
    dictionary=np.zeros((len(unique)+1,2),np.uint64);dictionary[1:]=unique
    ids=np.zeros(near.shape,np.uint64);ids[active]=inverse.astype(np.uint64)+1
    gradient=np.stack(np.gradient(near,.001),-1);length=np.linalg.norm(gradient,axis=-1)
    codes=np.full(near.shape,255,np.uint64);nonzero=length>1.e-9
    codes[nonzero]=encode_normal(gradient[nonzero]/length[nonzero,None]).astype(np.uint64)
    magnitude=np.rint(length*31.5).clip(0,63).astype(np.uint64)
    cells=(original&np.uint64(65535))|(ids<<np.uint64(16))|(codes<<np.uint64(40))|(magnitude<<np.uint64(48))
    return cells,dictionary


@wp.func
def sample_optimization_data(field:HybridGuardField,point:wp.vec3):
    value=field.cap;gradient=wp.vec3(0.)
    local=(point-field.lower)/field.step
    x=int(wp.round(local[0]));y=int(wp.round(local[1]));z=int(wp.round(local[2]))
    if x>=0 and y>=0 and z>=0 and x<field.cells.shape[0] and y<field.cells.shape[1] and z<field.cells.shape[2]:
        cell=field.cells[x,y,z]
        delta=point-(field.lower+field.step*wp.vec3(float(x),float(y),float(z)))
        near=-.04+float(cell&wp.uint64(65535))*(.08/65535.)
        code=wp.uint32((cell>>wp.uint64(40))&wp.uint64(255))
        if code!=wp.uint32(255):gradient=normal_from_code(code)*(float((cell>>wp.uint64(48))&wp.uint64(63))/31.5)
        value=.01+wp.min(field.cap-.01,near+wp.dot(gradient,delta))
    return value,gradient


@wp.func
def patch_hybrid_data(field:HybridGuardField,point:wp.vec3,metadata:wp.uint32,
                      turn:wp.quat,moving:wp.quat,side:int,optimization:bool):
    if optimization:
        estimate,ascent=sample_optimization_data(field,point)
        return estimate,ascent,wp.vec3(0.)
    radius=float((metadata>>wp.uint32(8))&wp.uint32(255))*(.004/255.)
    value=field.cap;gradient=wp.vec3(0.);extreme=wp.vec3(0.)
    if optimization or radius>0.:
        local=(point-field.lower)/field.step
        x=int(wp.round(local[0]));y=int(wp.round(local[1]));z=int(wp.round(local[2]))
        if x>=0 and y>=0 and z>=0 and x<field.cells.shape[0] and y<field.cells.shape[1] and z<field.cells.shape[2]:
            cell=field.cells[x,y,z]
            delta=point-(field.lower+field.step*wp.vec3(float(x),float(y),float(z)))
            near=-.04+float(cell&wp.uint64(65535))*(.08/65535.)
            code=wp.uint32((cell>>wp.uint64(40))&wp.uint64(255))
            if code!=wp.uint32(255):gradient=normal_from_code(code)*(float((cell>>wp.uint64(48))&wp.uint64(63))/31.5)
            # Only the optimizer uses this affine local distance model. Its
            # derivative is the same stored ascent direction. Verification
            # retains the Lipschitz and complete-patch deductions below.
            lower=near+wp.dot(gradient,delta)
            if not optimization:lower=near-wp.length(delta)-radius-2.e-6
            value=.01+wp.min(field.cap-.01,lower)
            if not optimization and lower<2.e-5:
                index=int((cell>>wp.uint64(16))&wp.uint64(16777215))
                if index>0:
                    assert index<field.configurations.shape[0]
                    config=field.configurations[index]
                    old=(config[0]<<wp.uint64(16))|(cell&wp.uint64(65535))
                    value,gradient,extreme=packed_cell_data(old,delta,field.step,field.cap,metadata,turn,moving,side)
                    if config[1]!=wp.uint64(0):
                        other,other_gradient,other_extreme=packed_poly_data(config[1],delta,field.step,field.cap,metadata,turn,moving,side)
                        if other>value:value=other;gradient=other_gradient;extreme=other_extreme
        else:value=field.cap-radius
    return value,gradient,extreme


@wp.func
def patch_hybrid_bound(field:HybridGuardField,point:wp.vec3,metadata:wp.uint32,
                       turn:wp.quat,moving:wp.quat,side:int):
    value,gradient,extreme=patch_hybrid_data(field,point,metadata,turn,moving,side,False)
    return value


@wp.func
def sample_optimization_distance(field:HybridGuardField,point:wp.vec3):
    value,gradient=sample_optimization_data(field,point)
    return value
