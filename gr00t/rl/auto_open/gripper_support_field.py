"""Experimental one-read local separating-plane certificates for voxel guards.

Not selected by production. The original nearest-node distance bound remains
available in every cell. A second certificate separates the COMPLETE assigned
surface patch from the convex hull of nearby guard cubes; a radius bound keeps
that patch away from every omitted cube. No online triangle or neighbour loop.
"""
import numpy as np
import warp as wp
from gr00t.rl.auto_open.gripper_patch_cover import normal_from_code,slab_support,encode_normal

SUPPORT_HALF_WIDTH=3


@wp.struct
class SupportField:
    values:wp.array3d(dtype=wp.uint32)
    gradients:wp.array3d(dtype=wp.vec3)
    lower:wp.vec3
    step:float
    cap:float


@wp.kernel
def build_local_support(guard:wp.array3d(dtype=int),near:wp.array3d(dtype=float),
                        codes:wp.array3d(dtype=wp.uint32),step:float,
                        result:wp.array3d(dtype=wp.uint32)):
    x,y,z=wp.tid();value=near[x,y,z]
    first=wp.uint32(wp.clamp(wp.floor((value+.04)*(4095./.08)),0.,4095.))
    code=codes[x,y,z];intercept=float(-.01)
    if wp.abs(value)<=.006 and code!=wp.uint32(255):
        g=normal_from_code(code);maximum=float(-1.e3);found=bool(False)
        for dx in range(-3,4):
            for dy in range(-3,4):
                for dz in range(-3,4):
                    a=x+dx;b=y+dy;c=z+dz
                    if a>=0 and b>=0 and c>=0 and a<guard.shape[0] and b<guard.shape[1] and c<guard.shape[2]:
                        if guard[a,b,c]!=0:
                            maximum=wp.max(maximum,step*wp.dot(g,wp.vec3(float(dx),float(dy),float(dz))))
                            found=True
        intercept=.00999
        if found:
            intercept=-maximum-step*.5*(wp.abs(g[0])+wp.abs(g[1])+wp.abs(g[2]))-2.e-6
    else:
        code=wp.uint32(255)
    second=wp.uint32(wp.clamp(wp.floor((intercept+.01)*(4095./.02)),0.,4095.))
    result[x,y,z]=first|(second<<wp.uint32(12))|(code<<wp.uint32(24))


@wp.func
def patch_field_bound(field:SupportField,point:wp.vec3,metadata:wp.uint32,
                       turn:wp.quat,moving:wp.quat,side:int):
    radius=float((metadata>>wp.uint32(8))&wp.uint32(255))*(.004/255.)
    value=field.cap
    if radius>0.:
        local=(point-field.lower)/field.step
        x=int(wp.round(local[0]));y=int(wp.round(local[1]));z=int(wp.round(local[2]))
        if x>=0 and y>=0 and z>=0 and x<field.values.shape[0] and y<field.values.shape[1] and z<field.values.shape[2]:
            node=field.lower+field.step*wp.vec3(float(x),float(y),float(z));delta=point-node
            packed=field.values[x,y,z]
            near=-.04+float(packed&wp.uint32(4095))*(.08/4095.)
            lower=near-wp.length(delta)-radius-2.e-6
            code=packed>>wp.uint32(24)
            # Every omitted guard cube is outside this index window. The
            # entire assigned patch stays farther away than `far` from it.
            far=3.5*field.step-wp.max(wp.abs(delta)[0],wp.max(wp.abs(delta)[1],wp.abs(delta)[2]))-radius-2.e-6
            if code!=wp.uint32(255) and far>0.:
                g=normal_from_code(code)
                n=wp.quat_rotate(turn,normal_from_code(metadata&wp.uint32(255)))
                if side==1:n=wp.quat_rotate_inv(moving,n)
                positive=float((metadata>>wp.uint32(16))&wp.uint32(255))*(.004/255.)
                negative=float(metadata>>wp.uint32(24))*(.004/255.)
                cover=slab_support(n,radius,positive,negative,-g)
                intercept=-.01+float((packed>>wp.uint32(12))&wp.uint32(4095))*(.02/4095.)
                plane=intercept+wp.dot(g,delta)-cover-2.e-6
                lower=wp.max(lower,wp.min(plane,far))
            value=.01+wp.min(field.cap-.01,lower)
        else:
            # Outside the padded field, guard clearance is at least cap-10mm.
            value=field.cap-radius
    return value


@wp.struct
class GuardCellField:
    cells:wp.array3d(dtype=wp.uint64)
    lower:wp.vec3
    step:float
    cap:float


def pack_guard_cells(guard,nearest,plane_values,*,half_width=2):
    """One 64-bit cell: two distances, direction, local guard AABB and norm.

    Every occupied cube in the 5x5x5 neighbourhood is inside the stored AABB.
    This is preprocessing only. Eight bytes/cell replaces the old sixteen-byte
    scalar+gradient storage; the runtime still performs ONE indexed cell read.
    """
    from scipy.ndimage import maximum_filter
    if half_width!=2:raise ValueError('The current codec uses a two-cell half width')
    guard=np.asarray(guard,bool);nearest=np.asarray(nearest,np.float64)
    planes=np.asarray(plane_values,np.uint32)
    box=np.zeros(guard.shape,np.uint32)
    for axis in range(3):
        size=[5,5,5];size[axis]=1
        presence=maximum_filter(guard,size=size,mode='constant',cval=False)
        low=np.full(guard.shape,3,np.int8);high=np.full(guard.shape,-3,np.int8)
        for offset in range(-2,3):
            src=[slice(None)]*3;dst=[slice(None)]*3
            n=guard.shape[axis]
            src[axis]=slice(max(0,offset),min(n,n+offset))
            dst[axis]=slice(max(0,-offset),min(n,n-offset))
            active=presence[tuple(src)];destination=tuple(dst)
            low[destination]=np.where(active,np.minimum(low[destination],offset),low[destination])
            high[destination]=np.where(active,np.maximum(high[destination],offset),high[destination])
        empty=low>high
        a=np.where(empty,7,low+2).astype(np.uint32)
        b=np.where(empty,0,high+2).astype(np.uint32)
        box|=a<<np.uint32(6*axis);box|=b<<np.uint32(6*axis+3)
    first=np.floor((nearest+.04)*(65535./.08)).clip(0,65535).astype(np.uint64)
    plane=-.01+((planes>>12)&4095)*(.02/4095.)
    second=np.floor((plane+.01)*(65535./.02)).clip(0,65535).astype(np.uint64)
    code=(planes>>24).astype(np.uint64)
    g=np.stack(np.gradient(nearest,.001),-1)
    length=np.linalg.norm(g,axis=-1)
    # A disabled support plane still needs the true distance-field ascent
    # direction. Reusing its sentinel as the gradient erased that direction
    # after carving the mouth, where the old and new distance fields differ.
    repair=(code==255)&(length>1.e-9)
    code[repair]=encode_normal(g[repair]/length[repair,None]).astype(np.uint64)
    magnitude=np.rint(length*31.5).clip(0,63).astype(np.uint64)
    return first|(second<<np.uint64(16))|(code<<np.uint64(32))|(box.astype(np.uint64)<<np.uint64(40))|(magnitude<<np.uint64(58))


@wp.func
def slab_extreme(normal:wp.vec3,radius:float,positive:float,negative:float,direction:wp.vec3):
    height=wp.clamp(radius*wp.dot(normal,direction),-negative,positive)
    tangent=direction-wp.dot(normal,direction)*normal
    result=height*normal
    if wp.length_sq(tangent)>1.e-16:
        result+=wp.sqrt(wp.max(0.,radius*radius-height*height))*wp.normalize(tangent)
    return result


@wp.func
def packed_cell_data(cell:wp.uint64,delta:wp.vec3,step:float,cap:float,metadata:wp.uint32,
                     turn:wp.quat,moving:wp.quat,side:int):
    radius=float((metadata>>wp.uint32(8))&wp.uint32(255))*(.004/255.)
    value=cap;gradient=wp.vec3(0.);extreme=wp.vec3(0.)
    if radius>0.:
        near=-.04+float(cell&wp.uint64(65535))*(.08/65535.)
        lower=near-wp.length(delta)-radius-2.e-6
        code=wp.uint32((cell>>wp.uint64(32))&wp.uint64(255))
        if code!=wp.uint32(255):
            gradient=normal_from_code(code)*(float(cell>>wp.uint64(58))/31.5)
        far=2.5*step-wp.max(wp.abs(delta)[0],wp.max(wp.abs(delta)[1],wp.abs(delta)[2]))-radius-2.e-6
        if lower<=1.e-5 and far>0.:
            box=wp.uint32((cell>>wp.uint64(40))&wp.uint64(262143))
            if (box&wp.uint32(7))==wp.uint32(7):
                if far>lower:
                    axis=int(0)
                    if wp.abs(delta[1])>wp.abs(delta[axis]):axis=1
                    if wp.abs(delta[2])>wp.abs(delta[axis]):axis=2
                    gradient=wp.vec3(0.);gradient[axis]=-wp.sign(delta[axis])
                lower=wp.max(lower,far)
            else:
                n=wp.quat_rotate(turn,normal_from_code(metadata&wp.uint32(255)))
                if side==1:n=wp.quat_rotate_inv(moving,n)
                positive=float((metadata>>wp.uint32(16))&wp.uint32(255))*(.004/255.)
                negative=float(metadata>>wp.uint32(24))*(.004/255.)
                best=float(-1.e3)
                best_gradient=wp.vec3(0.)
                normal_axis=int(0);normal_offset=wp.vec3(0.)
                box_low=wp.vec3(0.);box_high=wp.vec3(0.)
                code=wp.uint32((cell>>wp.uint64(32))&wp.uint64(255))
                if code!=wp.uint32(255) and ((cell>>wp.uint64(16))&wp.uint64(65535))!=wp.uint64(0):
                    g=normal_from_code(code)
                    intercept=-.01+float((cell>>wp.uint64(16))&wp.uint64(65535))*(.02/65535.)
                    best=intercept+wp.dot(g,delta)-slab_support(n,radius,positive,negative,-g)-2.e-6
                    best_gradient=g
                for axis in range(3):
                    low=(float((box>>wp.uint32(6*axis))&wp.uint32(7))-2.-.5)*step
                    high=(float((box>>wp.uint32(6*axis+3))&wp.uint32(7))-2.+.5)*step
                    box_low[axis]=low;box_high[axis]=high
                    d=wp.vec3(0.);d[axis]=1.
                    if delta[axis]>high:
                        candidate=delta[axis]-high-slab_support(n,radius,positive,negative,-d)-2.e-6
                        if candidate>best:best=candidate;best_gradient=d
                    if delta[axis]<low:
                        candidate=low-delta[axis]-slab_support(n,radius,positive,negative,d)-2.e-6
                        if candidate>best:best=candidate;best_gradient=-d
                # The assigned full surface patch has its own separating
                # plane. A rotated thin patch can miss a box corner even
                # when none of the box's three face axes separates it.
                # This uses the SAME cell and metadata, with no new query.
                corner_low=box_low;corner_high=box_high
                for axis in range(3):
                    if n[axis]<0.:
                        corner_low[axis]=box_high[axis];corner_high[axis]=box_low[axis]
                candidate=wp.dot(n,delta-corner_high)-wp.min(negative,radius)-2.e-6
                if candidate>best:
                    best=candidate;best_gradient=n;normal_axis=1;normal_offset=corner_high-delta
                candidate=wp.dot(n,corner_low-delta)-wp.min(positive,radius)-2.e-6
                if candidate>best:
                    best=candidate;best_gradient=-n;normal_axis=1;normal_offset=corner_low-delta
                if best<=1.e-5:
                    nearest=wp.min(wp.max(delta,box_low),box_high)
                    direction=delta-nearest
                    if wp.length_sq(direction)>1.e-16:
                        g=wp.normalize(direction);corner=box_high
                        for axis in range(3):
                            if g[axis]<0.:corner[axis]=box_low[axis]
                        candidate=wp.dot(g,delta-corner)-slab_support(n,radius,positive,negative,-g)-2.e-6
                        if candidate>best:
                            best=candidate;best_gradient=g;normal_axis=0
                if wp.min(best,far)>lower:
                    gradient=best_gradient
                    extreme=slab_extreme(n,radius,positive,negative,-best_gradient)
                    # Here the separating axis rotates with the patch.
                    # Its aperture derivative is evaluated at the box's
                    # support corner, rather than at a patch extremizer.
                    if normal_axis!=0:extreme=normal_offset
                    if far<best:
                        axis=int(0)
                        if wp.abs(delta[1])>wp.abs(delta[axis]):axis=1
                        if wp.abs(delta[2])>wp.abs(delta[axis]):axis=2
                        gradient=wp.vec3(0.);gradient[axis]=-wp.sign(delta[axis]);extreme=wp.vec3(0.)
                lower=wp.max(lower,wp.min(best,far))
        value=.01+wp.min(cap-.01,lower)
    return value,gradient,extreme


@wp.func
def patch_cell_data(field:GuardCellField,point:wp.vec3,metadata:wp.uint32,
                     turn:wp.quat,moving:wp.quat,side:int):
    radius=float((metadata>>wp.uint32(8))&wp.uint32(255))*(.004/255.)
    value=field.cap;gradient=wp.vec3(0.);extreme=wp.vec3(0.)
    if radius>0.:
        local=(point-field.lower)/field.step
        x=int(wp.round(local[0]));y=int(wp.round(local[1]));z=int(wp.round(local[2]))
        if x>=0 and y>=0 and z>=0 and x<field.cells.shape[0] and y<field.cells.shape[1] and z<field.cells.shape[2]:
            node=field.lower+field.step*wp.vec3(float(x),float(y),float(z));delta=point-node
            value,gradient,extreme=packed_cell_data(field.cells[x,y,z],delta,field.step,field.cap,metadata,turn,moving,side)
        else:value=field.cap-radius
    return value,gradient,extreme


@wp.func
def patch_cell_bound(field:GuardCellField,point:wp.vec3,metadata:wp.uint32,
                     turn:wp.quat,moving:wp.quat,side:int):
    value,gradient,extreme=patch_cell_data(field,point,metadata,turn,moving,side)
    return value
