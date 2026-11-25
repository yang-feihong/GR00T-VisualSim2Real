"""Experimental complete-surface certificates on the EXISTING handle samples.

No production caller. Triangles are partitioned offline, without adding query
points. Each assigned patch lies in a sphere intersected with a thin slab.
The slab avoids treating a tangent surface patch as a ball through an obstacle.
Every patch vertex is bounded; convexity proves the same for its whole face.
"""
import numpy as np
import warp as wp
from scipy.spatial import cKDTree

PATCH_SPAN_M=.004


def encode_normal(normals):
    n=np.asarray(normals,np.float64)
    p=n[...,:2]/np.maximum(abs(n).sum(-1,keepdims=True),1.e-30)
    folded=(1.-abs(p[...,::-1]))*np.where(p>=0,1.,-1.)
    p=np.where((n[...,2]<0)[...,None],folded,p)
    # An odd 15x15 lattice contains zero: all six coordinate axes are exact.
    q=np.clip(np.rint((p+1.)*7.),0,14).astype(np.uint32)
    return q[...,0]+15*q[...,1]


def decode_normal(codes):
    codes=np.asarray(codes,np.uint32)
    x=(codes%15).astype(np.float64)/7.-1.
    y=(codes//15).astype(np.float64)/7.-1.
    z=1.-abs(x)-abs(y);t=np.maximum(-z,0.)
    x+=np.where(x>=0,-t,t);y+=np.where(y>=0,-t,t)
    n=np.stack((x,y,z),-1)
    return n/np.linalg.norm(n,axis=-1,keepdims=True)


@wp.func
def normal_from_code(code:wp.uint32):
    x=float(code%wp.uint32(15))/7.-1.
    y=float(code/wp.uint32(15))/7.-1.
    z=1.-wp.abs(x)-wp.abs(y);t=wp.max(-z,0.)
    if x>=0.:x-=t
    else:x+=t
    if y>=0.:y-=t
    else:y+=t
    return wp.normalize(wp.vec3(x,y,z))


@wp.func
def slab_support(normal:wp.vec3,radius:float,positive:float,negative:float,direction:wp.vec3):
    """Upper bound of max direction.d on a centred sphere intersected by a slab."""
    value=float(0.)
    if radius>0.:
        a=wp.clamp(wp.dot(normal,direction),-1.,1.)
        height=positive
        if a<0.:
            a=-a;height=negative
        c=wp.clamp(height/radius,0.,1.)
        value=radius
        if a>c:
            value=radius*(a*c+wp.sqrt(wp.max(0.,1.-a*a))*wp.sqrt(wp.max(0.,1.-c*c)))
    return value


def surface_patch_cover(triangles,cloud,radius,*,max_rounds=40,voronoi_tolerance_m=None):
    """Partition EVERY original triangle and certify patches on existing points.

    Assignment need not be a Voronoi cell: the complete subtriangle is assigned
    to its nearest-centroid sample only when all its vertices fit the sphere.
    Longest-edge subdivision is an exact partition. Finite numerical reserves
    and upward packing are separate from the unchanged sampling budget.
    """
    triangles=np.asarray(triangles,np.float64)
    cloud=np.asarray(cloud,np.float64)
    if radius<=0 or radius>=PATCH_SPAN_M:
        raise ValueError('A certified positive radius below the packing span is required')
    if voronoi_tolerance_m is not None and voronoi_tolerance_m<=0:
        raise ValueError('Voronoi boundary subdivision tolerance must be positive')
    tree=cKDTree(cloud);pending=triangles.copy();parents=np.arange(len(triangles))
    accepted=[];assigned=[];parent_bank=[]
    for _ in range(max_rounds):
        if not len(pending):break
        owner=tree.query(pending.mean(1))[1]
        delta=pending-cloud[owner,None,:]
        upper=np.linalg.norm(delta,axis=-1).max(1)
        done=upper<=radius-1.e-9
        if voronoi_tolerance_m is not None:
            # Interior Voronoi assignments are exact: squared-distance
            # differences are affine, so the same nearest owner at all three
            # vertices owns the entire triangle. Only boundary triangles are
            # refined; their final conservative bounds still include ALL
            # vertices. This tightens existing per-point bounds offline,
            # without adding a single runtime sample or metadata byte.
            nearest=tree.query(pending.reshape(-1,3))[1].reshape(-1,3)
            stable=(nearest==owner[:,None]).all(1)
            longest=np.maximum.reduce((np.linalg.norm(pending[:,1]-pending[:,0],axis=-1),
                np.linalg.norm(pending[:,2]-pending[:,1],axis=-1),
                np.linalg.norm(pending[:,0]-pending[:,2],axis=-1)))
            done&=stable|(longest<=voronoi_tolerance_m)
        if done.any():
            accepted.append(pending[done]);assigned.append(owner[done]);parent_bank.append(parents[done])
        active=pending[~done];active_parent=parents[~done]
        edges=np.stack((active[:,1]-active[:,0],active[:,2]-active[:,1],active[:,0]-active[:,2]),1)
        edge=np.linalg.norm(edges,axis=-1).argmax(1)
        order=(edge[:,None]+np.arange(3)[None])%3
        active=np.take_along_axis(active,order[...,None],axis=1)
        mid=(active[:,0]+active[:,1])*.5
        pending=np.concatenate((np.stack((active[:,0],mid,active[:,2]),1),np.stack((mid,active[:,1],active[:,2]),1)))
        parents=np.concatenate((active_parent,active_parent))
    if len(pending):
        raise ValueError('Patch partition did not complete; never silently waive uncovered faces')
    patches=np.concatenate(accepted);owners=np.concatenate(assigned);parent_ids=np.concatenate(parent_bank)
    cross=np.cross(patches[:,1]-patches[:,0],patches[:,2]-patches[:,0])
    normal=np.zeros_like(cloud);np.add.at(normal,owners,cross)
    length=np.linalg.norm(normal,axis=1)
    normal[length>1.e-20]/=length[length>1.e-20,None]
    normal[length<=1.e-20]=[0.,0.,1.]
    code=encode_normal(normal);normal=decode_normal(code)
    delta=patches-cloud[owners,None,:]
    projected=(delta*normal[owners,None,:]).sum(-1)
    r=np.zeros(len(cloud));positive=np.zeros_like(r);negative=np.zeros_like(r)
    np.maximum.at(r,owners,np.linalg.norm(delta,axis=-1).max(1))
    np.maximum.at(positive,owners,projected.max(1))
    np.maximum.at(negative,owners,-projected.min(1))
    bounds=np.stack((r,positive,negative),-1)
    # Quantize AFTER decoding the normal, so octahedral angular error is
    # included in the measured slab heights rather than hand-waved away.
    packed=np.ceil((bounds+1.e-8)*(255./PATCH_SPAN_M)).astype(np.uint32)
    unused=r==0.;packed[unused]=0
    if (packed>255).any():raise ValueError('Patch dimensions exceed packing range')
    metadata=code|(packed[:,0]<<8)|(packed[:,1]<<16)|(packed[:,2]<<24)
    area=np.linalg.norm(cross,axis=1)*.5;covered=np.bincount(parent_ids,weights=area,minlength=len(triangles))
    original_area=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)*.5
    if not np.allclose(covered,original_area,rtol=1.e-10,atol=1.e-18):
        raise ValueError('Triangle partition changed the original surface area')
    return dict(metadata=metadata.astype(np.uint32),normals=normal,radii=packed[:,0]*(PATCH_SPAN_M/255.),
                positive=packed[:,1]*(PATCH_SPAN_M/255.),negative=packed[:,2]*(PATCH_SPAN_M/255.),
                patches=patches,owners=owners,parent_ids=parent_ids,
                maximum_parent_area_error=np.array(abs(covered-original_area).max()))
