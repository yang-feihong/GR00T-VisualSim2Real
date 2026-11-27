"""Batched conservative volume covers for the handle-only soft objective.

A 3mm voxel intersecting an original convex part is retained by its hull-plane
broad phase. Its enclosing sphere covers that entire voxel. The union therefore
covers the authored hand volume, including its interior, without taking a
global convex hull across separate parts. Nearest CAD surface distance minus sphere radius is a
conservative proximity surrogate, not a collision certificate. Centroid winding
checks retain deep containment. Hard/contact queries never call this module.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch
import warp as wp

from gr00t.rl.robot_control.motion_math import _quat_conjugate, _quat_multiply
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

CELL_SIZE_M = .003
# Fused kernels transform one point per thread; no pose*vertex workspace is
# materialized. This bound applies only to the soft query, not hard geometry.
POSE_BATCH_SIZE = 4096


@dataclass
class VolumeCover:
    fixed: torch.Tensor
    moving: torch.Tensor
    fixed_centroids: torch.Tensor
    moving_centroids: torch.Tensor
    radius: float


def _cover(parts, cell):
    from scipy.spatial import ConvexHull
    occupied = []
    for part in parts:
        points = part.detach().double().cpu().numpy()
        low = np.floor(points.min(0)/cell).astype(np.int64)
        high = np.floor(points.max(0)/cell).astype(np.int64)
        grid = np.stack(np.meshgrid(*(np.arange(a,b+1) for a,b in zip(low,high)),indexing='ij'),-1).reshape(-1,3)
        # Degenerate authored triangle parts keep their bounded grid cover.
        # Their broad phase may retain extra cells, never discard geometry.
        if len(points)<4 or np.linalg.matrix_rank(points-points[0],tol=1e-12)<3:
            occupied.append(grid)
            continue
        hull = ConvexHull(points)
        planes = np.unique(np.round(hull.equations,10),axis=0)
        allowance = np.abs(planes[:,:3]).sum(-1)*(cell/2)+1e-9
        kept=[]
        for begin in range(0,len(grid),512):
            cells=grid[begin:begin+512]
            centers=(cells+.5)*cell
            intersects=((centers@planes[:,:3].T+planes[:,3])<=allowance).all(-1)
            kept.append(cells[intersects])
        occupied.extend(kept)
    indices=np.unique(np.concatenate(occupied),axis=0)
    return (indices+.5)*cell


def volume_cover(model):
    """Static per-model preprocessing; never repeated per edge or environment."""
    cached=getattr(model,'_handle_soft_volume_cover',None)
    if cached is not None:
        return cached
    spec=model.original_mesh_spec
    split=len(model.fixed_box_corners)
    groups=(spec.parts[:split],spec.parts[split:])
    points=[torch.as_tensor(_cover(parts,CELL_SIZE_M),device=model.pivot.device,dtype=torch.float32).contiguous() for parts in groups]
    centers=[torch.stack([p.mean(0) for p in parts]).float().contiguous() for parts in groups]
    cached=VolumeCover(*points,*centers,CELL_SIZE_M*math.sqrt(3)/2+1e-6)
    model._handle_soft_volume_cover=cached
    return cached


@wp.func
def rotate(q: wp.vec4, p: wp.vec3):
    v=wp.vec3(q[1],q[2],q[3])
    return p+2.*(q[0]*wp.cross(v,p)+wp.cross(v,wp.cross(v,p)))


@wp.kernel
def mesh_cover_gaps(meshes: wp.array2d(dtype=wp.uint64), indices: wp.array(dtype=wp.int64),
                    centers: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                    q: wp.array(dtype=wp.vec4), radius: float, cap: float,
                    lower: wp.array2d(dtype=wp.vec3), upper: wp.array2d(dtype=wp.vec3),
                    result: wp.array(dtype=wp.float32)):
    pose,point=wp.tid()
    index=int(indices[pose])
    if result[pose] <= 0. or index<0:
        return
    x=p[pose]+rotate(q[pose],centers[point])
    for component in range(meshes.shape[1]):
        mesh=meshes[index,component]
        if mesh!=wp.uint64(0):
            delta=wp.max(wp.max(lower[index,component]-x,x-upper[index,component]),wp.vec3(0.))
            if wp.length_sq(delta) <= (cap+radius)*(cap+radius):
                query=wp.mesh_query_point_no_sign(mesh,x,cap+radius)
                if query.result:
                    nearest=wp.mesh_eval_position(mesh,query.face,query.u,query.v)
                    gap=wp.max(0.,wp.length(nearest-x)-radius)
                    wp.atomic_min(result,pose,gap)


@wp.kernel
def mesh_centroid_inside(meshes: wp.array2d(dtype=wp.uint64), indices: wp.array(dtype=wp.int64),
                         centers: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                         q: wp.array(dtype=wp.vec4), lower: wp.array2d(dtype=wp.vec3),
                         upper: wp.array2d(dtype=wp.vec3), result: wp.array(dtype=wp.float32)):
    pose,point=wp.tid()
    index=int(indices[pose])
    if result[pose] <= 0. or index<0:
        return
    x=p[pose]+rotate(q[pose],centers[point])
    for component in range(meshes.shape[1]):
        mesh=meshes[index,component]
        if mesh!=wp.uint64(0):
            lo=lower[index,component]
            hi=upper[index,component]
            if x[0]>=lo[0] and x[0]<=hi[0] and x[1]>=lo[1] and x[1]<=hi[1] and x[2]>=lo[2] and x[2]<=hi[2]:
                query=wp.mesh_query_point_sign_winding_number(mesh,x,1.e6)
                if query.result and query.sign<0.:
                    wp.atomic_min(result,pose,0.)


@wp.kernel
def box_cover_gaps(centers: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
                   q: wp.array(dtype=wp.vec4), boxes: wp.array2d(dtype=wp.vec3),
                   axes: wp.array3d(dtype=wp.vec3), half: wp.array2d(dtype=wp.vec3),
                   radius: float, result: wp.array(dtype=wp.float32)):
    pose,point=wp.tid()
    if result[pose] <= 0.:
        return
    x=p[pose]+rotate(q[pose],centers[point])
    for b in range(boxes.shape[1]):
        h=half[pose,b]
        if wp.min(h[0],wp.min(h[1],h[2]))>0.:
            v=x-boxes[pose,b]
            local=wp.vec3(wp.dot(v,axes[pose,b,0]),wp.dot(v,axes[pose,b,1]),wp.dot(v,axes[pose,b,2]))
            distance=wp.length(wp.max(wp.abs(local)-h,wp.vec3(0.)))
            wp.atomic_min(result,pose,wp.max(0.,distance-radius))


def supports_soft_cover(scene):
    if hasattr(scene,'clear_convex_pairs'):
        return False
    if hasattr(scene,'mesh_groups'):
        return (scene.room is None and all(supports_soft_cover(g) for _,g in scene.mesh_groups))
    if hasattr(scene,'components'):
        return all(supports_soft_cover(c) for c in scene.components)
    if hasattr(scene,'geometries'):
        return scene.ground_z is None
    return hasattr(scene,'centers') and hasattr(scene,'half')


def _mesh_bank(scene):
    """Upload immutable BVH IDs once; CUDA selects each pose's CAD directly.

    Bounds stay on device. Runtime batches never materialize environment/CAD
    IDs on the CPU and never launch a separate query per environment or CAD.
    """
    bank=getattr(scene,'_handle_soft_mesh_bank',None)
    if bank is not None:
        return bank
    groups=[g.components if hasattr(g,'components') else (g,) for g in scene.geometries]
    width=max(1,max(map(len,groups)))
    ids=[];lower=[];upper=[]
    device=scene.origins.device
    zero=torch.zeros(3,device=device,dtype=torch.float32)
    for components in groups:
        ids.append([g.mesh.id for g in components]+[0]*(width-len(components)))
        lower.append(torch.stack([g.points.amin(0).float() for g in components]+[zero]*(width-len(components))))
        upper.append(torch.stack([g.points.amax(0).float() for g in components]+[zero]*(width-len(components))))
    bank=(wp.array(np.asarray(ids,dtype=np.uint64),dtype=wp.uint64,device=str(device)),torch.stack(lower).contiguous(),torch.stack(upper).contiguous())
    scene._handle_soft_mesh_bank=bank
    return bank


def _scene_gap(scene, rows, poses, cover, cap, result):
    device=result.device
    stream=wp.stream_from_torch(torch.cuda.current_stream(device))
    def vec(value):return wp.from_torch(value.float().contiguous(),dtype=wp.vec3)
    def quat(value):return wp.from_torch(value.float().contiguous(),dtype=wp.vec4)
    def launch(kernel,dim,inputs):
        wp.launch(kernel,dim=dim,inputs=inputs,device=str(device),stream=stream)
    def local_poses(origin,orientation):
        inv=_quat_conjugate(orientation)
        return [(_quat_rotate(inv,p-origin),_quat_multiply(inv,q)) for p,q in poses]
    def boxes(centers,axes,half,local):
        for (p,q),points in zip(local,(cover.fixed,cover.moving)):
            launch(box_cover_gaps,(len(rows),len(points)),[vec(points),vec(p),quat(q),vec(centers),
                vec(axes.transpose(-1,-2)),vec(half),cover.radius,wp.from_torch(result)])
    if hasattr(scene,'mesh_groups'):
        for _,group in scene.mesh_groups:
            _scene_gap(group,rows,poses,cover,cap,result)
        for index,center,axes,half in scene.box_groups:
            body=scene.body[rows,index,:7]
            boxes(center[rows],axes[rows],half[rows],local_poses(body[:,:3],body[:,3:]))
    elif hasattr(scene,'components'):
        for component in scene.components:
            _scene_gap(component,rows,poses,cover,cap,result)
    elif hasattr(scene,'geometries'):
        if not scene.geometries:
            return
        ids,lower,upper=_mesh_bank(scene)
        indices=scene.scene_indices[rows].long().contiguous()
        if scene.orientations is None:
            local=[(p-scene.origins[rows],q) for p,q in poses]
        else:
            local=local_poses(scene.origins[rows],scene.orientations[rows])
        for (p,q),points,centroids in zip(local,(cover.fixed,cover.moving),(cover.fixed_centroids,cover.moving_centroids)):
            launch(mesh_centroid_inside,(len(rows),len(centroids)),[ids,
                wp.from_torch(indices),vec(centroids),vec(p),quat(q),vec(lower),vec(upper),wp.from_torch(result)])
            launch(mesh_cover_gaps,(len(rows),len(points)),[ids,
                wp.from_torch(indices),vec(points),vec(p),quat(q),cover.radius,cap,vec(lower),vec(upper),wp.from_torch(result)])
    else:
        boxes(scene.centers[rows],scene.axes[rows],scene.half[rows],poses)


def soft_clearance(geometry, positions, orientations, maximum_distance, query_mask):
    """Only a ranking surrogate. All published paths still need hard certification."""
    active=torch.ones(positions.shape[:-1],device=positions.device,dtype=torch.bool) if query_mask is None else query_mask
    output=positions.new_full(positions.shape[:-1],maximum_distance)
    finite=torch.isfinite(positions).all(-1)&torch.isfinite(orientations).all(-1)
    output[active & ~finite]=0.
    owner,sample=torch.where(active & finite)
    if not len(owner):
        return output
    cover=volume_cover(geometry.model)
    for begin in range(0,len(owner),POSE_BATCH_SIZE):
        oi,si=owner[begin:begin+POSE_BATCH_SIZE],sample[begin:begin+POSE_BATCH_SIZE]
        p,q=positions[oi,si].double(),orientations[oi,si].double()
        angle=geometry.apertures[oi,0 if geometry.apertures.shape[1]==1 else si]
        finite_angle=torch.isfinite(angle)
        output[oi[~finite_angle],si[~finite_angle]]=0.
        oi,si,p,q,angle=oi[finite_angle],si[finite_angle],p[finite_angle],q[finite_angle],angle[finite_angle]
        if not len(oi):
            continue
        turn=geometry.model.moving_pose(angle)
        poses=[(p,q),(p+_quat_rotate(q,geometry.model.pivot),_quat_multiply(q,turn))]
        value=torch.full((len(oi),),maximum_distance,device=p.device,dtype=torch.float32)
        _scene_gap(geometry.scene.scene,geometry.rows[oi],poses,cover,maximum_distance,value)
        output[oi,si]=value.to(output.dtype)
    return output
