"""Experimental fixed-address refinement of the concave guard's local bounds.

One indexed 16-byte cell, equal to the original scalar+gradient cell storage.
The second word bounds three disjoint bands of the SAME occupied voxels. It
never changes the obstacle geometry, sampling cloud, or spatial query count.
"""
import numpy as np
import warp as wp
from gr00t.rl.auto_open.gripper_support_field import packed_cell_data
from gr00t.rl.auto_open.gripper_patch_cover import normal_from_code,slab_support

GuardWords=wp.types.vector(length=2,dtype=wp.uint64)


@wp.struct
class SplitGuardField:
    cells:wp.array3d(dtype=GuardWords)
    lower:wp.vec3
    step:float
    cap:float


def _shift(a,axis,offset):
    out=np.zeros_like(a);n=a.shape[axis]
    src=[slice(None)]*3;dst=[slice(None)]*3
    src[axis]=slice(max(0,offset),min(n,n+offset))
    dst[axis]=slice(max(0,-offset),min(n,n-offset))
    out[tuple(dst)]=a[tuple(src)]
    return out


def split_guard_words(guard,original_cells):
    """Offline exact cover by three AABBs; pick the tightest coordinate bands."""
    from scipy.ndimage import maximum_filter
    guard=np.asarray(guard,bool)
    best=np.full(guard.shape,1000,np.uint16);packed=np.zeros(guard.shape,np.uint64)
    bands=[(-2,-1),(0,0),(1,2)]
    for split in range(3):
        word=np.zeros(guard.shape,np.uint64);score=np.zeros(guard.shape,np.uint16)
        for group,(begin,end)in enumerate(bands):
            box=np.zeros(guard.shape,np.uint32);volume=np.ones(guard.shape,np.uint16)
            for axis in range(3):
                size=[5,5,5];size[axis]=1
                if axis!=split:
                    size[split]=1
                    restricted=_shift(guard,split,begin)
                    if end!=begin:restricted|=_shift(guard,split,end)
                    presence=maximum_filter(restricted,size=size,mode='constant',cval=False)
                else:
                    presence=maximum_filter(guard,size=size,mode='constant',cval=False)
                low=np.full(guard.shape,3,np.int8);high=np.full(guard.shape,-3,np.int8)
                offsets=range(begin,end+1)if axis==split else range(-2,3)
                for offset in offsets:
                    active=_shift(presence,axis,offset)
                    low=np.where(active,np.minimum(low,offset),low)
                    high=np.where(active,np.maximum(high,offset),high)
                empty=low>high
                box|=np.where(empty,7,low+2).astype(np.uint32)<<np.uint32(6*axis)
                box|=np.where(empty,0,high+2).astype(np.uint32)<<np.uint32(6*axis+3)
                volume*=np.maximum(0,high-low+1).astype(np.uint16)
            score+=volume;word|=box.astype(np.uint64)<<np.uint64(18*group)
        take=score<best;best=np.minimum(best,score);packed=np.where(take,word,packed)
    original=np.asarray(original_cells,np.uint64)
    old_box=(original>>np.uint64(40))&np.uint64(262143)
    old_volume=np.ones(guard.shape,np.uint16)
    for axis in range(3):
        low=((old_box>>np.uint64(6*axis))&np.uint64(7)).astype(np.int16)
        high=((old_box>>np.uint64(6*axis+3))&np.uint64(7)).astype(np.int16)
        old_volume*=np.maximum(0,high-low+1).astype(np.uint16)
    # Convex local boxes keep the original fast path; only a strict reduction
    # of the artificial filled volume enables the refinement arithmetic.
    packed|=(best<old_volume).astype(np.uint64)<<np.uint64(63)
    return np.stack((original,packed),-1)


@wp.func
def box_patch_gap(box:wp.uint32,delta:wp.vec3,step:float,n:wp.vec3,
                  radius:float,positive:float,negative:float):
    best=float(-1.e3);low=wp.vec3(0.);high=wp.vec3(0.)
    for axis in range(3):
        low[axis]=(float((box>>wp.uint32(6*axis))&wp.uint32(7))-2.-.5)*step
        high[axis]=(float((box>>wp.uint32(6*axis+3))&wp.uint32(7))-2.+.5)*step
        d=wp.vec3(0.);d[axis]=1.
        best=wp.max(best,delta[axis]-high[axis]-slab_support(n,radius,positive,negative,-d)-2.e-6)
        best=wp.max(best,low[axis]-delta[axis]-slab_support(n,radius,positive,negative,d)-2.e-6)
    corner_low=low;corner_high=high
    for axis in range(3):
        if n[axis]<0.:corner_low[axis]=high[axis];corner_high[axis]=low[axis]
    best=wp.max(best,wp.dot(n,delta-corner_high)-wp.min(negative,radius)-2.e-6)
    best=wp.max(best,wp.dot(n,corner_low-delta)-wp.min(positive,radius)-2.e-6)
    direction=delta-wp.min(wp.max(delta,low),high)
    if wp.length_sq(direction)>1.e-16:
        g=wp.normalize(direction);corner=high
        for axis in range(3):
            if g[axis]<0.:corner[axis]=low[axis]
        best=wp.max(best,wp.dot(g,delta-corner)-slab_support(n,radius,positive,negative,-g)-2.e-6)
    return best


@wp.func
def patch_split_data(field:SplitGuardField,point:wp.vec3,metadata:wp.uint32,
                     turn:wp.quat,moving:wp.quat,side:int):
    radius=float((metadata>>wp.uint32(8))&wp.uint32(255))*(.004/255.)
    value=field.cap;gradient=wp.vec3(0.);extreme=wp.vec3(0.)
    if radius>0.:
        local=(point-field.lower)/field.step
        x=int(wp.round(local[0]));y=int(wp.round(local[1]));z=int(wp.round(local[2]))
        if x>=0 and y>=0 and z>=0 and x<field.cells.shape[0] and y<field.cells.shape[1] and z<field.cells.shape[2]:
            words=field.cells[x,y,z]
            node=field.lower+field.step*wp.vec3(float(x),float(y),float(z));delta=point-node
            value,gradient,extreme=packed_cell_data(words[0],delta,field.step,field.cap,metadata,turn,moving,side)
            far=2.5*field.step-wp.max(wp.abs(delta)[0],wp.max(wp.abs(delta)[1],wp.abs(delta)[2]))-radius-2.e-6
            if value<.01001 and far>1.e-5 and (words[1]>>wp.uint64(63))!=wp.uint64(0):
                n=wp.quat_rotate(turn,normal_from_code(metadata&wp.uint32(255)))
                if side==1:n=wp.quat_rotate_inv(moving,n)
                positive=float((metadata>>wp.uint32(16))&wp.uint32(255))*(.004/255.)
                negative=float(metadata>>wp.uint32(24))*(.004/255.)
                lower=far;valid=bool(True)
                for group in range(3):
                    box=wp.uint32((words[1]>>wp.uint64(18*group))&wp.uint64(262143))
                    if (box&wp.uint32(7))!=wp.uint32(7):
                        bound=box_patch_gap(box,delta,field.step,n,radius,positive,negative)
                        if bound<=1.e-5:
                            valid=False
                            break
                        lower=wp.min(lower,bound)
                if valid:
                    value=wp.max(value,.01+lower)
                    # Refinement is admitted only beyond the complete safety
                    # reserve. No avoidance step is needed on this branch.
                    gradient=wp.vec3(0.);extreme=wp.vec3(0.)
        else:value=field.cap-radius
    return value,gradient,extreme


@wp.func
def patch_split_bound(field:SplitGuardField,point:wp.vec3,metadata:wp.uint32,
                      turn:wp.quat,moving:wp.quat,side:int):
    value,gradient,extreme=patch_split_data(field,point,metadata,turn,moving,side)
    return value
