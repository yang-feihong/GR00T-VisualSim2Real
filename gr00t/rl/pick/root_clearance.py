"""Object-to-inner-palm triangle distance, batched on the planning device.

The inner palm is the solid bottom of the capture pocket, not the proximal
projection of either finger. Robot collider identities are asset geometry, never
object/episode exceptions. Distances may be capped by the requested query range.
"""
from functools import lru_cache
import math
import numpy as np
import torch
import warp as wp

ROOT_COLLIDER_TOKENS = ('fixed_convex_000', 'fixed_convex_001', 'fixed_convex_017')

@lru_cache(maxsize=1)
def _root_triangles_cpu():
    from pxr import Usd
    from gr00t.rl.utils.b2z1_asset import ROBOT_USD
    from gr00t.rl.robot_control.geometry import _read_collider_points
    stage=Usd.Stage.Open(str(ROBOT_USD))
    body=next(p for p in stage.Traverse() if p.GetName()=='link06')
    geometry=_read_collider_points(stage,body,ROOT_COLLIDER_TOKENS)
    t=(geometry.triangles_body-np.array([.1,0,0],dtype=np.float32))@np.array([[1,0,0],[0,0,1],[0,-1,0]],dtype=np.float32)
    n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-15)
    # Jaw-facing main-palm skin. Exclude rear mounting/internal faces of the
    # same convex components. This is calibrated to the deployed robot TCP.
    keep=(n[:,0]>.1)&(t.mean(1)[:,0]>.015)
    if not keep.any():raise ValueError('Deployed robot has no inner-palm surface')
    return np.ascontiguousarray(t[keep])

@lru_cache(maxsize=8)
def root_surface_triangles(device='cpu'):
    return torch.as_tensor(_root_triangles_cpu().copy(),device=device,dtype=torch.float32)


@lru_cache(maxsize=8)
def root_axial_support_vertices(device='cpu'):
    """Exact projection extrema need only the fixed palm's convex-hull vertices."""
    from scipy.spatial import ConvexHull
    vertices = np.unique(_root_triangles_cpu().reshape(-1, 3), axis=0)
    vertices = vertices[ConvexHull(vertices).vertices]
    return torch.as_tensor(vertices.copy(), device=device, dtype=torch.float32)

@wp.func
def _edge_point(p:wp.vec3,a:wp.vec3,b:wp.vec3):
    e=b-a
    return a+wp.clamp(wp.dot(p-a,e)/wp.max(wp.dot(e,e),1.e-20),0.,1.)*e

@wp.func
def _triangle_point(p:wp.vec3,a:wp.vec3,b:wp.vec3,c:wp.vec3):
    ab=b-a;ac=c-a;n=wp.cross(ab,ac);nn=wp.dot(n,n)
    q=p-n*(wp.dot(p-a,n)/wp.max(nn,1.e-20))
    best=_edge_point(p,a,b)
    r=_edge_point(p,b,c)
    if wp.length_sq(p-r)<wp.length_sq(p-best):best=r
    r=_edge_point(p,c,a)
    if wp.length_sq(p-r)<wp.length_sq(p-best):best=r
    # Cross-product halfspaces avoid cancellation in aa*cc-bb*bb on the
    # extremely slender triangles produced by CAD surface clipping. A zero
    # Gram determinant must not turn an exterior plane projection into a hit.
    if nn>1.e-20 and wp.dot(wp.cross(ab,q-a),n)>=0. and wp.dot(wp.cross(c-b,q-b),n)>=0. and wp.dot(wp.cross(a-c,q-c),n)>=0.:best=q
    return best

@wp.func
def _segment_hits(p:wp.vec3,q:wp.vec3,a:wp.vec3,b:wp.vec3,c:wp.vec3):
    n=wp.cross(b-a,c-a);d=wp.dot(q-p,n)
    hit=False
    if wp.abs(d)>1.e-14:
        t=wp.dot(a-p,n)/d
        if t>=0. and t<=1.:
            x=p+t*(q-p)
            hit=wp.length_sq(x-_triangle_point(x,a,b,c))<1.e-14
    return hit

@wp.func
def _triangle_distance2(a:wp.vec3,b:wp.vec3,c:wp.vec3,d:wp.vec3,e:wp.vec3,f:wp.vec3):
    best=float(1.e20)
    for i in range(3):
        p=a;q=b
        if i==1:p=b;q=c
        if i==2:p=c;q=a
        best=wp.min(best,wp.length_sq(p-_triangle_point(p,d,e,f)))
        if _segment_hits(p,q,d,e,f):best=0.
        for j in range(3):
            r=d;s=e
            if j==1:r=e;s=f
            if j==2:r=f;s=d
            if i==0:
                best=wp.min(best,wp.length_sq(r-_triangle_point(r,a,b,c)))
                if _segment_hits(r,s,a,b,c):best=0.
            u=q-p;v=s-r;w=p-r
            aa=wp.dot(u,u);bb=wp.dot(u,v);cc=wp.dot(v,v);dd=wp.dot(u,w);ee=wp.dot(v,w);den=aa*cc-bb*bb
            if wp.abs(den)>1.e-18:
                ss=(bb*ee-cc*dd)/den;tt=(aa*ee-bb*dd)/den
                if ss>=0. and ss<=1. and tt>=0. and tt<=1.:
                    best=wp.min(best,wp.length_sq(p+ss*u-r-tt*v))
    return best

@wp.kernel
def _surface_gap(meshes:wp.array(dtype=wp.uint64),origins:wp.array(dtype=wp.vec3),frames:wp.array(dtype=wp.vec4),stride:int,poses:wp.array(dtype=wp.vec3),turns:wp.array(dtype=wp.vec4),triangles:wp.array(dtype=wp.vec3),active:wp.array(dtype=wp.int32),lower:wp.array(dtype=wp.vec3),upper:wp.array(dtype=wp.vec3),cap:float,result:wp.array(dtype=float),containment:int):
    pose,face=wp.tid()
    if active[pose]==0 or result[pose]<0.:return
    row=pose//stride;of=frames[row];oq=wp.quat(of[1],of[2],of[3],of[0]);q=turns[pose];rq=wp.quat(q[1],q[2],q[3],q[0])
    offset=wp.quat_rotate_inv(oq,poses[pose]-origins[row])
    rot=wp.mul(wp.quat_inverse(oq),rq)
    a=offset+wp.quat_rotate(rot,triangles[face*3]);b=offset+wp.quat_rotate(rot,triangles[face*3+1]);c=offset+wp.quat_rotate(rot,triangles[face*3+2])
    lo=wp.min(wp.min(a,b),c);hi=wp.max(wp.max(a,b),c)
    sep=wp.max(wp.max(lo-upper[row],lower[row]-hi),wp.vec3(0.))
    if wp.length_sq(sep)>cap*cap:return
    center=(a+b+c)/3.
    if containment!=0 and center[0]>=lower[row][0] and center[0]<=upper[row][0] and center[1]>=lower[row][1] and center[1]<=upper[row][1] and center[2]>=lower[row][2] and center[2]<=upper[row][2]:
        inside=wp.mesh_query_point(meshes[row],center,2.)
        if inside.result and inside.sign<0.:
            wp.atomic_min(result,pose,-1.e-6)
            return
    query=wp.mesh_query_aabb(meshes[row],lo-wp.vec3(cap),hi+wp.vec3(cap));index=int(0)
    best=cap*cap
    while wp.mesh_query_aabb_next(query,index):
        i=wp.mesh_get_index(meshes[row],index*3);j=wp.mesh_get_index(meshes[row],index*3+1);k=wp.mesh_get_index(meshes[row],index*3+2)
        d=wp.mesh_get_point(meshes[row],i);e=wp.mesh_get_point(meshes[row],j);f=wp.mesh_get_point(meshes[row],k)
        best=wp.min(best,_triangle_distance2(a,b,c,d,e,f))
    wp.atomic_min(result,pose,wp.sqrt(best))

_BOUNDS={}

@lru_cache(maxsize=32)
def _axial_target_points(geometries):
    from gr00t.rl.pick.tensor_rows import pad_device_rows
    return pad_device_rows([g.points for g in geometries])


def root_axial_clearance(target, positions, orientations, axis):
    """Signed projection gap along insertion, independent of transverse offset.

    Compare the target's near support plane with the selected inner palm's
    leading support plane. Negative means their axial intervals already overlap.
    Subtract world origins before projecting to retain large-scene precision.
    """
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    shape = positions.shape[:-1]
    expand = (len(target.origins),) + (1,) * (len(shape)-1)
    inverse = target.orientations.to(positions).reshape(*expand, 4).clone()
    inverse[..., 1:] *= -1
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate
    local_axis = _quat_rotate(inverse, axis)
    cloud, mask = _axial_target_points(tuple(target.geometries))
    cloud = cloud[target.scene_indices].to(positions)
    mask = mask[target.scene_indices]
    # Keep vertices separate from pose dimensions, without materializing XYZ
    # coordinates for every target vertex at every pose.
    projection = torch.einsum('n...d,nvd->n...v', local_axis, cloud)
    mask = mask.reshape(len(mask), *((1,)*(len(shape)-1)), mask.shape[-1])
    near = projection.masked_fill(~mask, torch.inf).amin(-1)
    offset = target.origins.to(positions).reshape(*expand, 3)-positions
    near = near + (offset*axis).sum(-1)
    inverse_q = orientations.clone(); inverse_q[..., 1:] *= -1
    palm_axis = _quat_rotate(inverse_q, axis)
    palm = root_axial_support_vertices(str(positions.device)).to(positions)
    front = torch.einsum('...d,vd->...v', palm_axis, palm).amax(-1)
    return near-front


def _bounds(target):
    key=(tuple(int(g.mesh.id) for g in target.geometries),str(target.device))
    if key not in _BOUNDS:
        if len(_BOUNDS)>32:_BOUNDS.clear()
        _BOUNDS[key]=(torch.stack([g.points.amin(0) for g in target.geometries]),torch.stack([g.points.amax(0) for g in target.geometries]),target.geometries)
    a,b,_keepalive=_BOUNDS[key];return a[target.scene_indices].contiguous(),b[target.scene_indices].contiguous()

def root_surface_clearance(target,positions,orientations,*,maximum_distance_m=.0061,query_mask=None):
    """Exact triangle minimum up to cap; negative signals a contained root face.

    Shapes are (environments, poses..., 3/4). Target is the corresponding
    BatchedSceneGeometry, so all environments and poses share one GPU launch.
    """
    return triangle_surface_clearance(target, positions, orientations,
        root_surface_triangles(str(positions.device)),
        maximum_distance_m=maximum_distance_m, query_mask=query_mask)


def triangle_surface_clearance(target, positions, orientations, triangles, *,
                               maximum_distance_m, query_mask=None, signed_containment=True):
    """Exact finite-surface triangle distance with the shared target BVH."""
    shape=positions.shape[:-1]
    if len(shape)<1 or shape[0]!=len(target.mesh_ids):raise ValueError('Root query rows must match object geometry')
    if maximum_distance_m<=0:raise ValueError('Root query range must be positive')
    active=torch.ones(shape,device=positions.device,dtype=torch.int32) if query_mask is None else query_mask.to(dtype=torch.int32,device=positions.device)
    if active.shape!=shape:raise ValueError('Root query mask must match poses')
    p,q=target._mesh_local(positions,orientations)
    backend_origins,backend_orientations=target._backend_frames()
    t=triangles.to(device=p.device,dtype=torch.float32).contiguous();low,high=_bounds(target)
    gap=p.new_full((len(p),),maximum_distance_m)
    if not len(t):return gap.reshape(shape).to(positions.dtype)
    wp.launch(_surface_gap,dim=(len(p),len(t)),inputs=[wp.from_torch(target.mesh_ids,dtype=wp.uint64),wp.from_torch(backend_origins,dtype=wp.vec3),wp.from_torch(backend_orientations,dtype=wp.vec4),math.prod(shape[1:]),wp.from_torch(p,dtype=wp.vec3),wp.from_torch(q,dtype=wp.vec4),wp.from_torch(t.reshape(-1,3),dtype=wp.vec3),wp.from_torch(active.flatten().contiguous(),dtype=wp.int32),wp.from_torch(low,dtype=wp.vec3),wp.from_torch(high,dtype=wp.vec3),maximum_distance_m,wp.from_torch(gap),int(signed_containment)],device=str(p.device),stream=wp.stream_from_torch(torch.cuda.current_stream(p.device)) if p.is_cuda else None)
    return gap.reshape(shape).to(positions.dtype)


def object_geometry(vertices,faces,orientations=None):
    """Asset preprocessing: build once per actual collider/scale, not per pose."""
    from gr00t.rl.scene.scene_geometry import SceneGeometry
    from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry
    mesh=SceneGeometry(vertices,faces,device=str(vertices.device))
    count=1 if orientations is None else len(orientations)
    return BatchedSceneGeometry([mesh],torch.zeros(count,device=vertices.device,dtype=torch.long),vertices.new_zeros(count,3),orientations)
