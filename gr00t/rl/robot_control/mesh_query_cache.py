"""GPU-parallel original convex/triangle SAT, with per-query face projections.

Each cached face range scans every original transformed vertex in float32,
the same order and precision as the legacy predicate. BVH candidates, all
triangle/face/edge-cross axes, per-CAD labels, floor filtering and winding
containment retain their existing meaning. This module never changes poses,
clearance thresholds or route/search budgets.
"""
import torch
import warp as wp
from gr00t.rl.robot_control.convex_mesh_collision import axis_separates, meshes_clear

MAX_TRIANGLE_CANDIDATES = 1_000_000

@wp.kernel
def prepare_faces(points:wp.array3d(dtype=wp.vec3),counts:wp.array(dtype=wp.int32),faces:wp.array2d(dtype=wp.vec3i),face_counts:wp.array(dtype=wp.int32),active:wp.array2d(dtype=wp.int64),lookup:wp.array2d(dtype=wp.int32),normals:wp.array2d(dtype=wp.vec3),lower:wp.array2d(dtype=wp.float32),upper:wp.array2d(dtype=wp.float32)):
    q,f=wp.tid();i=int(active[q,0]);j=int(active[q,1])
    if f==0:lookup[i,j]=q
    if f<face_counts[j]:
        ids=faces[j,f];v0=points[i,j,ids[0]];axis=wp.cross(points[i,j,ids[1]]-v0,points[i,j,ids[2]]-v0);length=wp.length(axis);unit=wp.vec3(0.);lo=float(1.e30);hi=float(-1.e30)
        if length>1.e-9:
            unit=axis/length
            for v in range(counts[j]):
                value=wp.dot(unit,points[i,j,v]);lo=wp.min(lo,value);hi=wp.max(hi,value)
        normals[q,f]=unit;lower[q,f]=lo;upper[q,f]=hi


@wp.func
def containment(mesh:wp.uint64,center:wp.vec3,margin:float,labels:wp.array(dtype=wp.int32),i:int,j:int,result:wp.array3d(dtype=wp.int32)):
    inside=wp.mesh_query_point_sign_winding_number(mesh,center,1.e6)
    if inside.result and inside.sign<0.:
        nearest=wp.mesh_eval_position(mesh,inside.face,inside.u,inside.v)
        if wp.length(center-nearest)>wp.max(-margin,0.)+1.e-7:
            group=int(0)
            if labels.shape[0]>0:group=labels[inside.face]
            result[i,j,group]=0

@wp.kernel
def windows(mesh:wp.uint64,points:wp.array3d(dtype=wp.vec3),counts:wp.array(dtype=wp.int32),margins:wp.array(dtype=wp.float32),labels:wp.array(dtype=wp.int32),lower:wp.array2d(dtype=wp.vec3),upper:wp.array2d(dtype=wp.vec3),centers:wp.array2d(dtype=wp.vec3),surface_count:wp.array2d(dtype=wp.int32),result:wp.array3d(dtype=wp.int32)):
    i,j=wp.tid();lo=wp.vec3(1.e30);hi=wp.vec3(-1.e30);center=wp.vec3(0.)
    for v in range(counts[j]):
        p=points[i,j,v];lo=wp.min(lo,p);hi=wp.max(hi,p);center+=p
    center/=float(counts[j]);lower[i,j]=lo;upper[i,j]=hi;centers[i,j]=center
    pad=wp.max(margins[i],0.);query=wp.mesh_query_aabb(mesh,lo-wp.vec3(pad),hi+wp.vec3(pad));face=int(0);count=int(0)
    while wp.mesh_query_aabb_next(query,face):count+=1
    surface_count[i,j]=count
    if count==0:containment(mesh,center,margins[i],labels,i,j,result)

@wp.kernel
def gather(mesh:wp.uint64,lower:wp.array2d(dtype=wp.vec3),upper:wp.array2d(dtype=wp.vec3),margins:wp.array(dtype=wp.float32),starts:wp.array(dtype=wp.int64),surface_count:wp.array2d(dtype=wp.int32),candidates:wp.array(dtype=wp.vec3i)):
    i,j=wp.tid()
    if surface_count[i,j]>0:
        first=int(starts[i*surface_count.shape[1]+j]);pad=wp.max(margins[i],0.);query=wp.mesh_query_aabb(mesh,lower[i,j]-wp.vec3(pad),upper[i,j]+wp.vec3(pad));face=int(0);k=int(0)
        while wp.mesh_query_aabb_next(query,face):candidates[first+k]=wp.vec3i(i,j,face);k+=1

@wp.kernel
def triangle_axes(mesh:wp.uint64,points:wp.array3d(dtype=wp.vec3),counts:wp.array(dtype=wp.int32),margins:wp.array(dtype=wp.float32),ground:wp.array(dtype=wp.float32),candidates:wp.array(dtype=wp.vec3i),triangles:wp.array2d(dtype=wp.vec3),separated:wp.array(dtype=wp.int32)):
    q=wp.tid();ids=candidates[q];i=ids[0];j=ids[1];face=ids[2]
    a=wp.mesh_eval_position(mesh,face,1.,0.);b=wp.mesh_eval_position(mesh,face,0.,1.);c=wp.mesh_eval_position(mesh,face,0.,0.);triangles[q,0]=a;triangles[q,1]=b;triangles[q,2]=c;normal=wp.cross(b-a,c-a)
    floor=wp.max(a[2],wp.max(b[2],c[2]))<=ground[i]+.005 and wp.abs(normal[2])>=.99*wp.length(normal)
    clear=bool(floor)
    if not clear:clear=axis_separates(normal,points,i,j,counts[j],a,b,c,margins[i])
    separated[q]=int(clear)

@wp.kernel
def mesh_face_axes(active:wp.array(dtype=wp.int64),base:int,candidates:wp.array(dtype=wp.vec3i),triangles:wp.array2d(dtype=wp.vec3),face_counts:wp.array(dtype=wp.int32),lookup:wp.array2d(dtype=wp.int32),normals:wp.array2d(dtype=wp.vec3),lower:wp.array2d(dtype=wp.float32),upper:wp.array2d(dtype=wp.float32),margins:wp.array(dtype=wp.float32),separated:wp.array(dtype=wp.int32)):
    slot,f=wp.tid();q=int(active[base+slot]);ids=candidates[q];i=ids[0];j=ids[1];pose=lookup[i,j]
    if f<face_counts[j] and separated[q]==0:
        unit=normals[pose,f]
        if wp.dot(unit,unit)>0.:
            a=wp.dot(unit,triangles[q,0]);b=wp.dot(unit,triangles[q,1]);c=wp.dot(unit,triangles[q,2])
            if upper[pose,f]+margins[i]<=wp.min(a,wp.min(b,c))+1.e-7 or lower[pose,f]-margins[i]>=wp.max(a,wp.max(b,c))-1.e-7:wp.atomic_max(separated,q,1)

@wp.kernel
def edge_axes(active:wp.array(dtype=wp.int64),base:int,candidates:wp.array(dtype=wp.vec3i),triangles:wp.array2d(dtype=wp.vec3),points:wp.array3d(dtype=wp.vec3),counts:wp.array(dtype=wp.int32),edges:wp.array2d(dtype=wp.vec2i),edge_counts:wp.array(dtype=wp.int32),margins:wp.array(dtype=wp.float32),separated:wp.array(dtype=wp.int32)):
    slot,axis=wp.tid();q=int(active[base+slot]);ids=candidates[q];i=ids[0];j=ids[1];e=axis//3;k=axis%3
    if e<edge_counts[j] and separated[q]==0:
        pair=edges[j,e];edge=points[i,j,pair[1]]-points[i,j,pair[0]];a=triangles[q,0];b=triangles[q,1];c=triangles[q,2];other=b-a
        if k==1:other=c-b
        elif k==2:other=a-c
        if axis_separates(wp.cross(edge,other),points,i,j,counts[j],a,b,c,margins[i]):wp.atomic_max(separated,q,1)

@wp.kernel
def mark_hits(candidates:wp.array(dtype=wp.vec3i),separated:wp.array(dtype=wp.int32),labels:wp.array(dtype=wp.int32),result:wp.array3d(dtype=wp.int32)):
    q=wp.tid()
    if separated[q]==0:
        ids=candidates[q];group=int(0)
        if labels.shape[0]>0:group=labels[ids[2]]
        wp.atomic_min(result,ids[0],ids[1],group,0)

@wp.kernel
def contained(mesh:wp.uint64,centers:wp.array2d(dtype=wp.vec3),surface_count:wp.array2d(dtype=wp.int32),margins:wp.array(dtype=wp.float32),labels:wp.array(dtype=wp.int32),result:wp.array3d(dtype=wp.int32)):
    i,j=wp.tid()
    if surface_count[i,j]>0:
        clear=int(0)
        for group in range(result.shape[2]):clear+=result[i,j,group]
        if clear>0:containment(mesh,centers[i,j],margins[i],labels,i,j,result)

def mesh_pairs_cached(spec,vertices,mesh,margins,ground):
    n,p=vertices.shape[:2];device=vertices.device;stream=wp.stream_from_torch(torch.cuda.current_stream(device));points=vertices.float().contiguous();m=margins
    if n==0:
        return torch.ones((0,p,max(1,mesh.group_count)),device=device,dtype=torch.bool)
    result=torch.ones((n,p,max(1,mesh.group_count)),device=device,dtype=torch.int32);rw=wp.from_torch(result);pw=wp.from_torch(points,dtype=wp.vec3);mw=wp.from_torch(m);labels=wp.from_torch(mesh.face_groups)
    lo=torch.empty((n,p,3),device=device,dtype=torch.float32);hi=torch.empty_like(lo);centers=torch.empty_like(lo);count=torch.empty((n,p),device=device,dtype=torch.int32);lw=wp.from_torch(lo,dtype=wp.vec3);hw=wp.from_torch(hi,dtype=wp.vec3);cw=wp.from_torch(centers,dtype=wp.vec3);countw=wp.from_torch(count)
    wp.launch(windows,dim=(n,p),inputs=[mesh.mesh.id,pw,spec._wp[0],mw,labels,lw,hw,cw,countw,rw],device=str(device),stream=stream)
    flat=count.flatten().long();ends=flat.cumsum(0);total=int(ends[-1]);starts=(ends-flat).contiguous()
    if not total:return result.bool()
    if total>MAX_TRIANGLE_CANDIDATES:
        # Split poses/parts instead of dropping triangles or coarsening checks.
        if n>1:
            mid=n//2
            return torch.cat((mesh_pairs_cached(spec,vertices[:mid],mesh,m[:mid],ground[:mid]),
                              mesh_pairs_cached(spec,vertices[mid:],mesh,m[mid:],ground[mid:])),0)
        if p>1:
            mid=p//2
            first=spec.select_parts(torch.arange(mid,device=device))
            second=spec.select_parts(torch.arange(mid,p,device=device))
            return torch.cat((mesh_pairs_cached(first,vertices[:,:mid,:max(first.vertex_sizes)],mesh,m,ground),
                              mesh_pairs_cached(second,vertices[:,mid:,:max(second.vertex_sizes)],mesh,m,ground)),1)
        # A single enormous CAD overlap keeps the exact bounded-memory legacy
        # query; no candidate cap is ever interpreted as collision-free.
        wp.launch(meshes_clear,dim=(n,p),inputs=[mesh.mesh.id,pw,*spec._wp,
            mw,wp.from_torch(ground),labels,rw],device=str(device),stream=stream)
        return result.bool()
    candidates=torch.empty((total,3),device=device,dtype=torch.int32);candw=wp.from_torch(candidates,dtype=wp.vec3i)
    wp.launch(gather,dim=(n,p),inputs=[mesh.mesh.id,lw,hw,mw,wp.from_torch(starts),countw,candw],device=str(device),stream=stream)
    triangles=torch.empty((total,3,3),device=device,dtype=torch.float32);tw=wp.from_torch(triangles,dtype=wp.vec3);clear=torch.empty((total,),device=device,dtype=torch.int32);clearw=wp.from_torch(clear)
    wp.launch(triangle_axes,dim=total,inputs=[mesh.mesh.id,pw,spec._wp[0],mw,wp.from_torch(ground),candw,tw,clearw],device=str(device),stream=stream)
    active=torch.where(clear==0)[0].contiguous()
    if len(active):
        poses=torch.unique(candidates[active,:2],dim=0).long().contiguous();lookup=torch.full((n,p),-1,device=device,dtype=torch.int32);lookw=wp.from_torch(lookup);normals=torch.empty((len(poses),max(spec.face_sizes),3),device=device,dtype=torch.float32);lower=torch.empty(normals.shape[:2],device=device,dtype=torch.float32);upper=torch.empty_like(lower);nw=wp.from_torch(normals,dtype=wp.vec3);loww=wp.from_torch(lower);upw=wp.from_torch(upper)
        wp.launch(prepare_faces,dim=(len(poses),max(spec.face_sizes)),inputs=[pw,spec._wp[0],spec._wp[1],spec._wp[2],wp.from_torch(poses),lookw,nw,loww,upw],device=str(device),stream=stream)
        aw=wp.from_torch(active)
        for begin in range(0,len(active),4096):wp.launch(mesh_face_axes,dim=(min(4096,len(active)-begin),max(spec.face_sizes)),inputs=[aw,begin,candw,tw,spec._wp[2],lookw,nw,loww,upw,mw,clearw],device=str(device),stream=stream)
        active=torch.where(clear==0)[0].contiguous();aw=wp.from_torch(active)
        for begin in range(0,len(active),4096):wp.launch(edge_axes,dim=(min(4096,len(active)-begin),3*max(spec.edge_sizes)),inputs=[aw,begin,candw,tw,pw,spec._wp[0],spec._wp[3],spec._wp[4],mw,clearw],device=str(device),stream=stream)
    wp.launch(mark_hits,dim=total,inputs=[candw,clearw,labels,rw],device=str(device),stream=stream)
    wp.launch(contained,dim=(n,p),inputs=[mesh.mesh.id,cw,countw,mw,labels,rw],device=str(device),stream=stream)
    return result.bool()
