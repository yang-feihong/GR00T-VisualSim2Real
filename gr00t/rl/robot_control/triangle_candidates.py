"""Bounded BVH candidate enumeration; every original triangle remains queryable."""
import torch
import warp as wp

_CANDIDATE_LIMIT = 262144


@wp.kernel
def count_candidates(mesh:wp.uint64,lower:wp.array(dtype=wp.vec3),upper:wp.array(dtype=wp.vec3),counts:wp.array(dtype=wp.int32)):
    i=wp.tid();lo=lower[i];hi=upper[i];count=int(0)
    if wp.isfinite(lo[0]) and wp.isfinite(lo[1]) and wp.isfinite(lo[2]) and wp.isfinite(hi[0]) and wp.isfinite(hi[1]) and wp.isfinite(hi[2]):
        query=wp.mesh_query_aabb(mesh,lo,hi);face=int(0)
        while wp.mesh_query_aabb_next(query,face):count+=1
    counts[i]=count


@wp.kernel
def gather_candidates(mesh:wp.uint64,lower:wp.array(dtype=wp.vec3),upper:wp.array(dtype=wp.vec3),counts:wp.array(dtype=wp.int32),starts:wp.array(dtype=wp.int64),skip:int,output:wp.array(dtype=wp.vec2i)):
    i=wp.tid()
    if counts[i]>0:
        query=wp.mesh_query_aabb(mesh,lower[i],upper[i]);face=int(0);offset=int(0)
        while wp.mesh_query_aabb_next(query,face):
            target=int(starts[i])+offset-skip
            if target>=0 and target<output.shape[0]:output[target]=wp.vec2i(i,face)
            offset+=1


def triangle_candidates(mesh,lower,upper):
    """Yield bounded owner/face tensors; split queries rather than dropping hits."""
    if not len(lower):return
    device=lower.device
    # Outward float rounding only widens BVH selection. Callers reapply their
    # original FP64 AABB and geometric predicates to these exact triangles.
    lo=torch.nextafter(lower.float(),torch.full_like(lower,dtype=torch.float32,fill_value=-torch.inf)).contiguous()
    hi=torch.nextafter(upper.float(),torch.full_like(upper,dtype=torch.float32,fill_value=torch.inf)).contiguous()
    stream=wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type=='cuda' else None
    count=torch.empty(len(lo),device=device,dtype=torch.int32)
    wp.launch(count_candidates,dim=len(lo),inputs=[mesh.id,wp.from_torch(lo,dtype=wp.vec3),wp.from_torch(hi,dtype=wp.vec3),wp.from_torch(count)],device=str(device),stream=stream)
    ends=count.long().cumsum(0);total=int(ends[-1])
    if not total:return
    if total>_CANDIDATE_LIMIT and len(lo)>1:
        middle=len(lo)//2
        yield from triangle_candidates(mesh,lower[:middle],upper[:middle])
        for owner,face in triangle_candidates(mesh,lower[middle:],upper[middle:]):yield owner+middle,face
        return
    starts=(ends-count).contiguous()
    for offset in range(0,total,_CANDIDATE_LIMIT):
        output=torch.empty((min(_CANDIDATE_LIMIT,total-offset),2),device=device,dtype=torch.int32)
        wp.launch(gather_candidates,dim=len(lo),inputs=[mesh.id,wp.from_torch(lo,dtype=wp.vec3),wp.from_torch(hi,dtype=wp.vec3),wp.from_torch(count),wp.from_torch(starts),offset,wp.from_torch(output,dtype=wp.vec2i)],device=str(device),stream=stream)
        yield output[:,0].long(),output[:,1].long()
