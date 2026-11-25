"""Experimental one-read empty-polytope certificates for the SAME voxel guard.

Up to three supporting halfspaces exclude every occupied cube in the local
window. The original sample cloud and complete surface-patch bounds are reused.
No online neighbour, ray, or triangle traversal is introduced.
"""
import numpy as np
import sys
import warp as wp
from gr00t.rl.auto_open.gripper_patch_cover import normal_from_code,slab_support
from gr00t.rl.auto_open.gripper_support_field import slab_extreme


@wp.struct
class PolyGuardField:
    cells:wp.array3d(dtype=wp.uint64)
    lower:wp.vec3
    step:float
    cap:float


@wp.func
def direction_code(n:wp.vec3):
    p=n/(wp.abs(n[0])+wp.abs(n[1])+wp.abs(n[2]))
    x=p[0];y=p[1]
    if p[2]<0.:
        sx=float(1.);sy=float(1.)
        if x<0.:sx=-1.
        if y<0.:sy=-1.
        x=(1.-wp.abs(p[1]))*sx;y=(1.-wp.abs(p[0]))*sy
    a=wp.uint32(wp.clamp(wp.round((x+1.)*7.),0.,14.))
    b=wp.uint32(wp.clamp(wp.round((y+1.)*7.),0.,14.))
    return a+wp.uint32(15)*b


@wp.func
def pack_plane(g:wp.uint32,b:float):
    distance=wp.uint64(wp.clamp(wp.floor((b+.016)*(4095./.032)),0.,4095.))
    return wp.uint64(g)|(distance<<wp.uint64(8))


@wp.kernel
def build_poly_cells(guard:wp.array3d(dtype=int),near:wp.array3d(dtype=float),
                     codes:wp.array3d(dtype=wp.uint32),step:float,
                     output:wp.array3d(dtype=wp.uint64)):
    x,y,z=wp.tid();gcode=codes[x,y,z]
    packed=pack_plane(gcode,near[x,y,z])
    if guard[x,y,z]==0 and near[x,y,z]<=.006:
        normals=wp.mat33(0.);intercepts=wp.vec3(0.);word=wp.uint64(0)
        count=int(0);complete=bool(False)
        for stage in range(4):
            found=bool(False);closest=wp.vec3(0.);selected=wp.vec3(0.);minimum=float(1.e3)
            for dx in range(-2,3):
                for dy in range(-2,3):
                    for dz in range(-2,3):
                        a=x+dx;b=y+dy;c=z+dz
                        if a>=0 and b>=0 and c>=0 and a<guard.shape[0] and b<guard.shape[1] and c<guard.shape[2]:
                            if guard[a,b,c]!=0:
                                center=step*wp.vec3(float(dx),float(dy),float(dz));covered=bool(False)
                                for j in range(3):
                                    if j<count:
                                        n=normals[j]
                                        support=wp.dot(n,center)+step*.5*(wp.abs(n[0])+wp.abs(n[1])+wp.abs(n[2]))+intercepts[j]
                                        if support<=0.:covered=True
                                if not covered:
                                    q=wp.min(wp.max(wp.vec3(0.),center-wp.vec3(step*.5)),center+wp.vec3(step*.5))
                                    distance=wp.length_sq(q)
                                    if distance<minimum:
                                        minimum=distance;closest=q;selected=center;found=True
            if not found:
                complete=True
                break
            if stage==3:break
            code=direction_code(-wp.normalize(closest));n=normal_from_code(code)
            plane_intercept=-wp.dot(n,selected)-step*.5*(wp.abs(n[0])+wp.abs(n[1])+wp.abs(n[2]))-2.e-6
            plane=pack_plane(code,plane_intercept);intercept=-.016+float(plane>>wp.uint64(8))*(.032/4095.)
            normals[stage]=n;intercepts[stage]=intercept
            word|=plane<<wp.uint64(20*stage);count+=1
        if complete:
            if count==0:packed=wp.uint64(4)<<wp.uint64(60)
            else:packed=word|(wp.uint64(count)<<wp.uint64(60))
    output[x,y,z]=packed


@wp.func
def packed_poly_data(cell:wp.uint64,delta:wp.vec3,step:float,cap:float,metadata:wp.uint32,
                     turn:wp.quat,moving:wp.quat,side:int):
    radius=float((metadata>>wp.uint32(8))&wp.uint32(255))*(.004/255.)
    value=cap;gradient=wp.vec3(0.);extreme=wp.vec3(0.)
    if radius>0.:
        count=int(cell>>wp.uint64(60));lower=float(0.)
        if count==0:
            first=wp.uint32(cell&wp.uint64(255));b=-.016+float((cell>>wp.uint64(8))&wp.uint64(4095))*(.032/4095.)
            lower=b-wp.length(delta)-radius-2.e-6
            if first!=wp.uint32(255):gradient=normal_from_code(first)
        else:
            lower=2.5*step-wp.max(wp.abs(delta)[0],wp.max(wp.abs(delta)[1],wp.abs(delta)[2]))-radius-2.e-6
            if count<4:
                n=wp.quat_rotate(turn,normal_from_code(metadata&wp.uint32(255)))
                if side==1:n=wp.quat_rotate_inv(moving,n)
                positive=float((metadata>>wp.uint32(16))&wp.uint32(255))*(.004/255.)
                negative=float(metadata>>wp.uint32(24))*(.004/255.)
                for j in range(3):
                    if j<count:
                        plane=(cell>>wp.uint64(20*j))&wp.uint64(1048575)
                        g=normal_from_code(wp.uint32(plane&wp.uint64(255)))
                        intercept=-.016+float(plane>>wp.uint64(8))*(.032/4095.)
                        candidate=intercept+wp.dot(g,delta)-slab_support(n,radius,positive,negative,-g)-2.e-6
                        if candidate<lower:
                            lower=candidate;gradient=g;extreme=slab_extreme(n,radius,positive,negative,-g)
        value=.01+wp.min(cap-.01,lower)
    return value,gradient,extreme


@wp.func
def patch_poly_data(field:PolyGuardField,point:wp.vec3,metadata:wp.uint32,
                    turn:wp.quat,moving:wp.quat,side:int):
    radius=float((metadata>>wp.uint32(8))&wp.uint32(255))*(.004/255.)
    value=field.cap;gradient=wp.vec3(0.);extreme=wp.vec3(0.)
    if radius>0.:
        local=(point-field.lower)/field.step
        x=int(wp.round(local[0]));y=int(wp.round(local[1]));z=int(wp.round(local[2]))
        if x>=0 and y>=0 and z>=0 and x<field.cells.shape[0] and y<field.cells.shape[1] and z<field.cells.shape[2]:
            delta=point-(field.lower+field.step*wp.vec3(float(x),float(y),float(z)))
            value,gradient,extreme=packed_poly_data(field.cells[x,y,z],delta,field.step,field.cap,metadata,turn,moving,side)
        else:value=field.cap-radius
    return value,gradient,extreme


@wp.func
def patch_poly_bound(field:PolyGuardField,point:wp.vec3,metadata:wp.uint32,
                     turn:wp.quat,moving:wp.quat,side:int):
    value,gradient,extreme=patch_poly_data(field,point,metadata,turn,moving,side)
    return value


wp.set_module_options({'max_unroll':1,'enable_backward':False},module=sys.modules[__name__])
