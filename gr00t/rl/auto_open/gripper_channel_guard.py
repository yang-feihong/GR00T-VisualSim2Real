"""Exact triangle queries against a cached voxel-margin reference volume.

This experiment replaces sample-cover deductions with whole-triangle/box SAT.
It does not certify that a voxel contact channel matches intended CAD semantics.
"""
import numpy as np
import warp as wp


def dyadic_boxes(mask, lower, step):
    """Partition exactly the occupied voxel union into disjoint dyadic boxes."""
    mask = np.asarray(mask, dtype=bool)
    shape = tuple(1 << (int(n)-1).bit_length() for n in mask.shape)
    base = np.zeros(shape, dtype=bool)
    base[tuple(slice(0,n) for n in mask.shape)] = mask
    levels = [base]
    while min(levels[-1].shape)>1:
        a = levels[-1]; nx,ny,nz = a.shape
        levels.append(a.reshape(nx//2,2,ny//2,2,nz//2,2).all(axis=(1,3,5)))
    centres = []; halves = []
    for level, occupied in enumerate(levels):
        if level+1<len(levels):
            parent = levels[level+1]
            covered = parent.repeat(2,0).repeat(2,1).repeat(2,2)
            leaves = occupied & ~covered
        else:
            leaves = occupied
        indices = np.argwhere(leaves)
        width = step*(2**level)
        centres.append(np.asarray(lower)-step*.5+(indices+.5)*width)
        halves.append(np.full((len(indices),3),width*.5))
    return np.concatenate(centres), np.concatenate(halves)


@wp.func
def _separated(a:wp.vec3,b:wp.vec3,c:wp.vec3,axis:wp.vec3,half:wp.vec3):
    pa=wp.dot(a,axis);pb=wp.dot(b,axis);pc=wp.dot(c,axis)
    radius=wp.dot(wp.abs(axis),half)
    return wp.min(pa,wp.min(pb,pc))>radius or wp.max(pa,wp.max(pb,pc)) < -radius


@wp.func
def triangle_box_overlap(a:wp.vec3,b:wp.vec3,c:wp.vec3,centre:wp.vec3,half:wp.vec3):
    a=a-centre;b=b-centre;c=c-centre
    overlap=bool(True)
    for axis_index in range(3):
        axis=wp.vec3(0.);axis[axis_index]=1.
        if _separated(a,b,c,axis,half):overlap=False
    e0=b-a;e1=c-b;e2=a-c
    if _separated(a,b,c,wp.cross(e0,e1),half):overlap=False
    for edge_index in range(3):
        edge=e0
        if edge_index==1:edge=e1
        if edge_index==2:edge=e2
        for axis_index in range(3):
            axis=wp.vec3(0.);axis[axis_index]=1.
            if _separated(a,b,c,wp.cross(edge,axis),half):overlap=False
    return overlap


@wp.kernel
def _audit_triangles(points:wp.array(dtype=wp.vec3),mesh:wp.uint64,
                     centres:wp.array(dtype=wp.vec3),halves:wp.array(dtype=wp.vec3),
                     result:wp.array(dtype=wp.int32)):
    i=wp.tid();a=points[3*i];b=points[3*i+1];c=points[3*i+2]
    query=wp.mesh_query_aabb(mesh,wp.min(a,wp.min(b,c)),wp.max(a,wp.max(b,c)))
    box=int(0);hit=int(-1)
    while wp.mesh_query_aabb_next(query,box):
        if triangle_box_overlap(a,b,c,centres[box],halves[box]):
            hit=box
            break
    result[i]=hit+1


class ChannelGuard:
    """AABB BVH proxies + exact box geometry; no online CAD-face traversal."""
    def __init__(self,centres,halves,*,device='cpu'):
        self.device=device
        centres=np.asarray(centres,dtype=np.float64).reshape(-1,3)
        halves=np.asarray(halves,dtype=np.float64).reshape(-1,3)
        self.empty=not len(centres)
        if self.empty:return
        self.centres=wp.array(np.asarray(centres,dtype=np.float32),dtype=wp.vec3,device=device)
        self.halves=wp.array(np.asarray(halves,dtype=np.float32),dtype=wp.vec3,device=device)
        # A degenerate proxy triangle has EXACTLY the box's BVH bounds. Only
        # mesh_query_aabb is used; narrow phase always tests the actual box.
        proxies=np.stack((centres-halves,centres+halves,centres-halves),1)
        self.vertices=wp.array(proxies.astype(np.float32).reshape(-1,3),dtype=wp.vec3,device=device)
        self.indices=wp.array(np.arange(proxies.size//3,dtype=np.int32),dtype=wp.int32,device=device)
        self.mesh=wp.Mesh(self.vertices,self.indices)

    def intersects(self,triangles,*,return_boxes=False):
        triangles=np.asarray(triangles,dtype=np.float32)
        if self.empty:
            return np.full(len(triangles),-1,dtype=int) if return_boxes else np.zeros(len(triangles),dtype=bool)
        points=wp.array(triangles.reshape(-1,3),dtype=wp.vec3,device=self.device)
        result=wp.empty(len(triangles),dtype=wp.int32,device=self.device)
        wp.launch(_audit_triangles,dim=len(triangles),inputs=[points,self.mesh.id,self.centres,self.halves,result],device=self.device)
        indices=result.numpy()-1
        return indices if return_boxes else indices>=0
