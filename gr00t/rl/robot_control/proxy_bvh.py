"""Extract only local triangles from the existing immutable BVH for proxy setup."""
import torch
import warp as wp

@wp.kernel
def _local_faces(mesh:wp.uint64,lower:wp.vec3,upper:wp.vec3,faces:wp.array(dtype=wp.int32),count:wp.array(dtype=wp.int32)):
    query=wp.mesh_query_aabb(mesh,lower,upper);face=int(0);total=int(0)
    while wp.mesh_query_aabb_next(query,face):
        if total<faces.shape[0]:faces[total]=face
        total+=1
    count[0]=total


def local_triangles_serial_bvh(mesh,lower,upper):
    device=mesh.points.device;stream=wp.stream_from_torch(torch.cuda.current_stream(device))
    count=torch.zeros(1,device=device,dtype=torch.int32);capacity=262144
    while True:
        faces=torch.empty(capacity,device=device,dtype=torch.int32)
        wp.launch(_local_faces,dim=1,inputs=[mesh.mesh.id,wp.vec3(*lower.tolist()),wp.vec3(*upper.tolist()),wp.from_torch(faces),wp.from_torch(count)],device=str(device),stream=stream)
        total=int(count[0])
        if total<=capacity:break
        capacity=total
    ids=mesh.indices.long().reshape(-1,3)[faces[:total].long()]
    return mesh.points[ids]


@wp.kernel
def _parallel_local_faces(points:wp.array(dtype=wp.vec3),indices:wp.array(dtype=wp.int32),lower:wp.vec3,upper:wp.vec3,faces:wp.array(dtype=wp.int32),count:wp.array(dtype=wp.int32)):
    face=wp.tid()
    a=points[indices[face*3]];b=points[indices[face*3+1]];c=points[indices[face*3+2]]
    lo=wp.min(a,wp.min(b,c));hi=wp.max(a,wp.max(b,c))
    if lo[0]<=upper[0] and lo[1]<=upper[1] and lo[2]<=upper[2] and hi[0]>=lower[0] and hi[1]>=lower[1] and hi[2]>=lower[2]:
        slot=wp.atomic_add(count,0,1)
        faces[slot]=face


def local_triangles(mesh,lower,upper):
    """One batched AABB screen, avoiding a single-thread BVH enumeration.

    The immutable triangle buffer is streamed once during proxy construction;
    subsequent optimizer iterations query only the resulting distance fields.
    """
    device=mesh.points.device;stream=wp.stream_from_torch(torch.cuda.current_stream(device))
    count=torch.zeros(1,device=device,dtype=torch.int32)
    capacity=mesh.indices.numel()//3
    if not capacity:return mesh.points.new_empty((0,3,3))
    faces=torch.empty(capacity,device=device,dtype=torch.int32)
    wp.launch(_parallel_local_faces,dim=capacity,inputs=[wp.from_torch(mesh.points,dtype=wp.vec3),wp.from_torch(mesh.indices,dtype=wp.int32),wp.vec3(*lower.tolist()),wp.vec3(*upper.tolist()),wp.from_torch(faces),wp.from_torch(count)],device=str(device),stream=stream)
    total=int(count[0]);ids=mesh.indices.reshape(-1,3)[faces[:total].long()].long()
    return mesh.points[ids]


def local_triangle_chunks(mesh, lower, upper, chunk_faces=32768):
    """Stream the same complete AABB-selected faces with bounded vertex storage."""
    if chunk_faces < 1:
        raise ValueError('Triangle chunk size must be positive')
    capacity = mesh.indices.numel() // 3
    if not capacity:
        return
    device = mesh.points.device
    stream = wp.stream_from_torch(torch.cuda.current_stream(device))
    count = torch.zeros(1, device=device, dtype=torch.int32)
    faces = torch.empty(capacity, device=device, dtype=torch.int32)
    wp.launch(_parallel_local_faces, dim=capacity,
              inputs=[wp.from_torch(mesh.points, dtype=wp.vec3),
                      wp.from_torch(mesh.indices, dtype=wp.int32),
                      wp.vec3(*lower.tolist()), wp.vec3(*upper.tolist()),
                      wp.from_torch(faces), wp.from_torch(count)],
              device=str(device), stream=stream)
    total = int(count[0])
    for start in range(0, total, chunk_faces):
        ids = mesh.indices.reshape(-1, 3)[faces[start:min(total,start+chunk_faces)].long()].long()
        yield mesh.points[ids]

from gr00t.rl.robot_control.triangle_collision import triangle_box

@wp.kernel
def _raster(triangles:wp.array2d(dtype=wp.vec3),low:wp.vec2,cell:float,zlow:wp.array(dtype=float),zhigh:wp.array(dtype=float),image:wp.array3d(dtype=wp.int32)):
    face,layer=wp.tid();a=triangles[face,0];b=triangles[face,1];c=triangles[face,2]
    lower=wp.min(a,wp.min(b,c));upper=wp.max(a,wp.max(b,c))
    if upper[2]<zlow[layer] or lower[2]>zhigh[layer]:return
    x0=wp.max(0,int(wp.floor((lower[0]-low[0])/cell)));x1=wp.min(image.shape[2]-1,int(wp.ceil((upper[0]-low[0])/cell)))
    y0=wp.max(0,int(wp.floor((lower[1]-low[1])/cell)));y1=wp.min(image.shape[1]-1,int(wp.ceil((upper[1]-low[1])/cell)))
    half=wp.vec3(cell*.5,cell*.5,(zhigh[layer]-zlow[layer])*.5)
    for y in range(y0,y1+1):
        for x in range(x0,x1+1):
            center=wp.vec3(low[0]+float(x)*cell,low[1]+float(y)*cell,(zhigh[layer]+zlow[layer])*.5)
            if triangle_box(a-center,b-center,c-center,half):wp.atomic_max(image,layer,y,x,1)


def raster_triangles(triangles,image,low,cell,bands):
    if not len(triangles):return
    triangles=triangles.float().contiguous();device=triangles.device
    zl=torch.tensor([v[0] for v in bands],device=device,dtype=torch.float32);zh=torch.tensor([v[1] for v in bands],device=device,dtype=torch.float32)
    wp.launch(_raster,dim=(len(triangles),len(bands)),inputs=[wp.from_torch(triangles,dtype=wp.vec3),wp.vec2(*low),float(cell),wp.from_torch(zl),wp.from_torch(zh),wp.from_torch(image)],device=str(device),stream=wp.stream_from_torch(torch.cuda.current_stream(device)))
