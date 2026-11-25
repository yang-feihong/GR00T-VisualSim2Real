"""Same original convex SAT axes and support maps, retaining signed margins."""
import torch
import warp as wp
from gr00t.rl.robot_control.convex_mesh_collision import convex_graph_extreme

@wp.func
def graph_axis_gap(axis:wp.vec3d,points:wp.array3d(dtype=wp.vec3d),i:int,j:int,count:int,center:wp.vec3d,bx:wp.vec3d,by:wp.vec3d,bz:wp.vec3d,half:wp.vec3d,offsets:wp.array2d(dtype=wp.int32),neighbors:wp.array(dtype=wp.int32),seeds:wp.array2d(dtype=wp.int32),enabled:wp.array(dtype=wp.int32)):
    length=wp.length(axis)
    gap=wp.float64(-1.e30)
    if length>wp.float64(1.e-9):
        unit=axis/length
        low=wp.float64(1.e30)
        high=wp.float64(-1.e30)
        if enabled[j]!=0:
            low=convex_graph_extreme(points,i,j,count,unit,center,offsets,neighbors,seeds,False)
            high=convex_graph_extreme(points,i,j,count,unit,center,offsets,neighbors,seeds,True)
        else:
            for v in range(count):
                value=wp.dot(unit,points[i,j,v]-center)
                low=wp.min(low,value)
                high=wp.max(high,value)
        radius=wp.abs(wp.dot(unit,bx))*half[0]+wp.abs(wp.dot(unit,by))*half[1]+wp.abs(wp.dot(unit,bz))*half[2]
        gap=wp.max(low-radius,-radius-high)
    return gap

@wp.kernel
def obstacle_gaps(points:wp.array3d(dtype=wp.vec3d),counts:wp.array(dtype=wp.int32),centers:wp.array2d(dtype=wp.vec3d),axes:wp.array3d(dtype=wp.vec3d),halves:wp.array2d(dtype=wp.vec3d),cap:wp.float64,offsets:wp.array2d(dtype=wp.int32),neighbors:wp.array(dtype=wp.int32),seeds:wp.array2d(dtype=wp.int32),enabled:wp.array(dtype=wp.int32),result:wp.array3d(dtype=wp.float64)):
    i,j,k=wp.tid()
    center=centers[i,k]
    half=halves[i,k]
    gap=wp.float64(-1.e30)
    if wp.min(half[0],wp.min(half[1],half[2]))<=wp.float64(0.):gap=cap
    for a in range(3):
        if gap<cap:
            gap=wp.max(gap,graph_axis_gap(axes[i,k,a],points,i,j,counts[j],center,axes[i,k,0],axes[i,k,1],axes[i,k,2],half,offsets,neighbors,seeds,enabled))
    result[i,j,k]=wp.min(gap,cap)

@wp.kernel
def face_gaps(points:wp.array3d(dtype=wp.vec3d),faces:wp.array2d(dtype=wp.vec3i),face_counts:wp.array(dtype=wp.int32),supports:wp.array2d(dtype=wp.vec2i),centers:wp.array2d(dtype=wp.vec3d),axes:wp.array3d(dtype=wp.vec3d),halves:wp.array2d(dtype=wp.vec3d),cap:wp.float64,active:wp.array2d(dtype=wp.int64),result:wp.array3d(dtype=wp.float64)):
    n,f=wp.tid()
    i=int(active[n,0]);j=int(active[n,1]);k=int(active[n,2])
    if f<face_counts[j] and result[i,j,k]<cap:
        ids=faces[j,f]
        a=points[i,j,ids[0]]
        axis=wp.cross(points[i,j,ids[1]]-a,points[i,j,ids[2]]-a)
        length=wp.length(axis)
        if length>wp.float64(1.e-9):
            unit=axis/length
            pair=supports[j,f]
            center=centers[i,k];half=halves[i,k]
            lo=wp.dot(unit,points[i,j,pair[0]]-center)
            hi=wp.dot(unit,points[i,j,pair[1]]-center)
            radius=wp.abs(wp.dot(unit,axes[i,k,0]))*half[0]+wp.abs(wp.dot(unit,axes[i,k,1]))*half[1]+wp.abs(wp.dot(unit,axes[i,k,2]))*half[2]
            gap=wp.max(wp.min(lo,hi)-radius,-radius-wp.max(lo,hi))
            wp.atomic_max(result,i,j,k,wp.min(gap,cap))

@wp.kernel
def cross_gaps(points:wp.array3d(dtype=wp.vec3d),counts:wp.array(dtype=wp.int32),edges:wp.array2d(dtype=wp.vec2i),edge_counts:wp.array(dtype=wp.int32),centers:wp.array2d(dtype=wp.vec3d),axes:wp.array3d(dtype=wp.vec3d),halves:wp.array2d(dtype=wp.vec3d),cap:wp.float64,offsets:wp.array2d(dtype=wp.int32),neighbors:wp.array(dtype=wp.int32),seeds:wp.array2d(dtype=wp.int32),enabled:wp.array(dtype=wp.int32),active:wp.array2d(dtype=wp.int64),result:wp.array3d(dtype=wp.float64)):
    n,a=wp.tid()
    i=int(active[n,0]);j=int(active[n,1]);k=int(active[n,2])
    e=a//3
    if e<edge_counts[j] and result[i,j,k]<cap:
        ids=edges[j,e]
        edge=points[i,j,ids[1]]-points[i,j,ids[0]]
        gap=graph_axis_gap(wp.cross(edge,axes[i,k,a%3]),points,i,j,counts[j],centers[i,k],axes[i,k,0],axes[i,k,1],axes[i,k,2],halves[i,k],offsets,neighbors,seeds,enabled)
        wp.atomic_max(result,i,j,k,wp.min(gap,cap))

def signed_gaps(spec,vertices,centers,axes,half,cap):
    device=vertices.device
    out=torch.empty((len(vertices),len(spec.parts),centers.shape[1]),device=device,dtype=torch.float64)
    stream=wp.stream_from_torch(torch.cuda.current_stream(device))
    points=wp.from_torch(vertices.double().contiguous(),dtype=wp.vec3d)
    c=wp.from_torch(centers.double().contiguous(),dtype=wp.vec3d)
    a=wp.from_torch(axes.double().transpose(-1,-2).contiguous(),dtype=wp.vec3d)
    h=wp.from_torch(half.double().contiguous(),dtype=wp.vec3d)
    result=wp.from_torch(out)
    wp.launch(obstacle_gaps,dim=tuple(out.shape),inputs=[points,spec._wp[0],c,a,h,cap,*spec._wp_graph,result],device=str(device),stream=stream)
    active=torch.stack(torch.where(out<cap),-1).contiguous()
    if len(active):
        wp.launch(face_gaps,dim=(len(active),max(spec.face_sizes)),inputs=[points,spec._wp[1],spec._wp[2],wp.from_torch(spec.face_supports,dtype=wp.vec2i),c,a,h,cap,wp.from_torch(active),result],device=str(device),stream=stream)
        wp.launch(cross_gaps,dim=(len(active),3*max(spec.edge_sizes)),inputs=[points,spec._wp[0],spec._wp[3],spec._wp[4],c,a,h,cap,*spec._wp_graph,wp.from_torch(active),result],device=str(device),stream=stream)
    return out+1.e-7
