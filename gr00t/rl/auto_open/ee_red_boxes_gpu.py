"""Soft red-volume overlap against original scene triangles and OBBs.

The asset's conservative occupied cells are packed into disjoint cuboids with
exactly the same union. SAT probes entire triangles, retaining thin surfaces
and interior crossings; mesh winding also retains complete containment.
Only proposals use these approximate depths. Full admission is unchanged.
"""
import torch
import warp as wp
from contextlib import ExitStack
from .ee_soft_scene_gpu import PackedSoftScene
from .gripper_soft_objective import CLEARANCE_M

QUERY_MARGIN=wp.constant(CLEARANCE_M+1.e-6)

@wp.func
def axis_triangle(axis:wp.vec3,a:wp.vec3,b:wp.vec3,c:wp.vec3,h:wp.vec3):
    length=wp.length(axis);gap=float(-1.e6);normal=wp.vec3(0.);witness=wp.vec3(0.)
    if length>1.e-8:
        axis=axis/length;extent=wp.dot(wp.abs(axis),h)
        lo=wp.min(wp.dot(a,axis),wp.min(wp.dot(b,axis),wp.dot(c,axis)))
        hi=wp.max(wp.dot(a,axis),wp.max(wp.dot(b,axis),wp.dot(c,axis)))
        side=float(1.);gap=lo-extent
        if -extent-hi>gap:gap=-extent-hi;side=-1.
        normal=-axis*side;witness=wp.cw_mul(wp.vec3(wp.sign(axis[0]),wp.sign(axis[1]),wp.sign(axis[2])),h)*side
    return gap,normal,witness

@wp.func
def triangle_gap(a:wp.vec3,b:wp.vec3,c:wp.vec3,h:wp.vec3):
    best=float(-1.e6);normal=wp.vec3(0.);witness=wp.vec3(0.)
    for k in range(3):
        axis=wp.vec3(0.);axis[k]=1.
        gap,n,w=axis_triangle(axis,a,b,c,h)
        if gap>best:best=gap;normal=n;witness=w
    gap,n,w=axis_triangle(wp.cross(b-a,c-a),a,b,c,h)
    if gap>best:best=gap;normal=n;witness=w
    for edge in range(3):
        v=b-a
        if edge==1:v=c-b
        if edge==2:v=a-c
        for k in range(3):
            axis=wp.vec3(0.);axis[k]=1.
            gap,n,w=axis_triangle(wp.cross(v,axis),a,b,c,h)
            if gap>best:best=gap;normal=n;witness=w
    return best,normal,witness

@wp.func
def axis_box(axis:wp.vec3,c:wp.vec3,r:wp.mat33,other:wp.vec3,h:wp.vec3):
    length=wp.length(axis);gap=float(-1.e6);normal=wp.vec3(0.);witness=wp.vec3(0.)
    if length>1.e-8:
        axis=axis/length;extent=wp.dot(wp.abs(axis),h)
        relative=wp.transpose(r)*axis;radius=wp.dot(wp.abs(relative),other);middle=wp.dot(c,axis)
        side=float(1.);gap=middle-radius-extent
        if -extent-middle-radius>gap:gap=-extent-middle-radius;side=-1.
        normal=-axis*side;witness=wp.cw_mul(wp.vec3(wp.sign(axis[0]),wp.sign(axis[1]),wp.sign(axis[2])),h)*side
    return gap,normal,witness

@wp.func
def box_gap(c:wp.vec3,r:wp.mat33,other:wp.vec3,h:wp.vec3):
    best=float(-1.e6);normal=wp.vec3(0.);witness=wp.vec3(0.)
    for k in range(3):
        axis=wp.vec3(0.);axis[k]=1.
        gap,n,w=axis_box(axis,c,r,other,h)
        if gap>best:best=gap;normal=n;witness=w
        column=wp.vec3(r[0,k],r[1,k],r[2,k])
        gap,n,w=axis_box(column,c,r,other,h)
        if gap>best:best=gap;normal=n;witness=w
        for j in range(3):
            unit=wp.vec3(0.);unit[j]=1.
            gap,n,w=axis_box(wp.cross(column,unit),c,r,other,h)
            if gap>best:best=gap;normal=n;witness=w
    return best,normal,witness

@wp.kernel
def overlap(positions:wp.array(dtype=wp.vec3d),quaternions:wp.array(dtype=wp.vec4),
        local_centers:wp.array2d(dtype=wp.vec3),local_halves:wp.array2d(dtype=wp.vec3),local_axes:wp.vec4,
        owners:wp.array(dtype=wp.int64),poses_per_owner:int,
        meshes:wp.array2d(dtype=wp.uint64),mesh_low:wp.array2d(dtype=wp.vec3),mesh_high:wp.array2d(dtype=wp.vec3),origins:wp.array2d(dtype=wp.vec3d),turns:wp.array2d(dtype=wp.vec4d),
        centers:wp.array2d(dtype=wp.vec3d),axes:wp.array2d(dtype=wp.mat33),halves:wp.array2d(dtype=wp.vec3),
        distances:wp.array2d(dtype=float),normals:wp.array2d(dtype=wp.vec3),witnesses:wp.array2d(dtype=wp.vec3)):
    pose,box=wp.tid();row=pose//poses_per_owner;owner=owners[row];h=local_halves[pose,box]
    if h[0]<=0. or h[1]<=0. or h[2]<=0.:
        distances[pose,box]=.03;normals[pose,box]=wp.vec3(0.);witnesses[pose,box]=wp.vec3(0.);return
    q=quaternions[pose];rotation=wp.quat(q[1],q[2],q[3],q[0]);lq=wp.quat(local_axes[1],local_axes[2],local_axes[3],local_axes[0]);boxturn=rotation*lq
    lc=local_centers[pose,box];offset=wp.quat_rotate(rotation,lc);origin=positions[pose]+wp.vec3d(wp.float64(offset[0]),wp.float64(offset[1]),wp.float64(offset[2]))
    best=float(.03);normal=wp.vec3(0.);witness=wp.vec3(0.)
    br=wp.quat_to_matrix(boxturn)
    for primitive in range(centers.shape[1]):
        oh=halves[row,primitive]
        if oh[0]>0. and oh[1]>0. and oh[2]>0.:
            v=centers[row,primitive]-origin;c=wp.quat_rotate_inv(boxturn,wp.vec3(float(v[0]),float(v[1]),float(v[2])))
            r=wp.transpose(br)*axes[row,primitive]
            gap,n,w=box_gap(c,r,oh,h)
            if gap<best:best=gap;normal=wp.quat_rotate(boxturn,n);witness=lc+wp.quat_rotate(lq,w)
    for slot in range(meshes.shape[1]):
        mesh=meshes[owner,slot]
        if mesh==wp.uint64(0):continue
        turn=turns[owner,slot];mq=wp.quat(float(turn[1]),float(turn[2]),float(turn[3]),float(turn[0]))
        v=origin-origins[owner,slot];center=wp.quat_rotate_inv(mq,wp.vec3(float(v[0]),float(v[1]),float(v[2])))
        relative=wp.quat_inverse(mq)*boxturn;matrix=wp.quat_to_matrix(relative)
        extent=wp.vec3(wp.dot(wp.abs(wp.vec3(matrix[0,0],matrix[0,1],matrix[0,2])),h),wp.dot(wp.abs(wp.vec3(matrix[1,0],matrix[1,1],matrix[1,2])),h),wp.dot(wp.abs(wp.vec3(matrix[2,0],matrix[2,1],matrix[2,2])),h))+wp.vec3(QUERY_MARGIN)
        # A disjoint box cannot cross this mesh or be contained in its solid.
        # The full 2cm clearance band must reach the narrow-phase query.
        lo=mesh_low[owner,slot]-wp.vec3(.000004)
        hi=mesh_high[owner,slot]+wp.vec3(.000004)
        if center[0]+extent[0]<lo[0] or center[0]-extent[0]>hi[0] or center[1]+extent[1]<lo[1] or center[1]-extent[1]>hi[1] or center[2]+extent[2]<lo[2] or center[2]-extent[2]>hi[2]:continue
        query=wp.mesh_query_aabb(mesh,center-extent,center+extent);face=int(0);meshbest=float(.03)
        while wp.mesh_query_aabb_next(query,face):
            a=wp.quat_rotate_inv(relative,wp.mesh_eval_position(mesh,face,1.,0.)-center)
            b=wp.quat_rotate_inv(relative,wp.mesh_eval_position(mesh,face,0.,1.)-center)
            c=wp.quat_rotate_inv(relative,wp.mesh_eval_position(mesh,face,0.,0.)-center)
            gap,n,w=triangle_gap(a,b,c,h)
            meshbest=wp.min(meshbest,gap)
            if gap<best:best=gap;normal=wp.quat_rotate(boxturn,n);witness=lc+wp.quat_rotate(lq,w)
        if meshbest>=0.:
            inside=wp.mesh_query_point_sign_winding_number(mesh,center,1.e6)
            if inside.result and inside.sign<0.:
                nearest=wp.mesh_eval_position(mesh,inside.face,inside.u,inside.v);delta=nearest-center;distance=wp.length(delta);gap=-distance
                if gap<best:
                    best=gap;normal=wp.vec3(0.)
                    if distance>1.e-8:normal=wp.quat_rotate(mq,delta/distance)
                    witness=lc
    distances[pose,box]=best;normals[pose,box]=normal;witnesses[pose,box]=witness

class PackedRedBoxScene(PackedSoftScene):
    def __init__(self,scene,owners,*,resident_bank=False):
        from .ee_soft_scene_gpu import managed_owner_partitions
        owners=owners.reshape(-1).long().contiguous()
        self._managed_partitions=None if resident_bank else managed_owner_partitions(scene,owners)
        if self._managed_partitions is not None:
            self.scene=scene;self.device=owners.device;self.owners=owners
            return
        super().__init__(scene,owners,selected_bank=resident_bank)
        from .ee_soft_scene_gpu import _parts
        groups=([scene.room] if scene.room is not None else [])+[g for _,g in scene.mesh_groups]
        lows=[];highs=[]
        for group in groups:
            components=[list(_parts(g)) for g in group.geometries]
            width=max(map(len,components),default=0)
            for slot in range(width):
                lo=[];hi=[]
                for parts in components:
                    if slot>=len(parts):
                        lo.append(torch.zeros(3,device=self.device));hi.append(torch.zeros(3,device=self.device));continue
                    geometry=parts[slot]
                    bounds=getattr(geometry,'_ee_red_bounds',None)
                    if bounds is None:
                        points=getattr(geometry,'points',None)
                        if points is None:points=wp.to_torch(geometry.mesh.points)
                        bounds=(points.amin(0),points.amax(0))
                        geometry._ee_red_bounds=bounds
                    lo.append(bounds[0]);hi.append(bounds[1])
                lows.append(torch.stack(lo)[group.scene_indices.long()])
                highs.append(torch.stack(hi)[group.scene_indices.long()])
        n=self.bank.origins.shape[0] if self.bank.slots else int(self.owners.max())+1
        self._mesh_low=torch.stack(lows,1).float().contiguous() if lows else torch.empty((n,0,3),device=self.device)
        self._mesh_high=torch.stack(highs,1).float().contiguous() if highs else torch.empty((n,0,3),device=self.device)
        self.mesh_low=wp.from_torch(self._mesh_low,dtype=wp.vec3)
        self.mesh_high=wp.from_torch(self._mesh_high,dtype=wp.vec3)

    def overlap(self,positions,quaternions,local_centers,local_halves,local_axes):
        if self._managed_partitions is not None:
            shape=local_halves.shape[:-1]
            distances=torch.empty(shape,device=positions.device,dtype=torch.float32)
            normals=torch.empty((*shape,3),device=positions.device,dtype=torch.float32)
            witnesses=torch.empty_like(normals)
            for rows,parts in self._managed_partitions:
                caches={}
                for part in parts:
                    caches.setdefault(part._acceleration_cache,[]).append(part)
                with ExitStack() as stack:
                    for cache,geometries in caches.items():stack.enter_context(cache.pin(geometries))
                    query=PackedRedBoxScene(self.scene,self.owners[rows],resident_bank=True)
                    d,g,w=query.overlap(positions[rows],quaternions[rows],local_centers[rows],local_halves[rows],local_axes)
                    distances[rows]=d;normals[rows]=g;witnesses[rows]=w
            return distances,normals,witnesses
        shape=local_halves.shape[:-1];p=positions.reshape(-1,3).double().contiguous();q=quaternions.reshape(-1,4).float().contiguous();c=local_centers.reshape(len(p),-1,3).float().contiguous();h=local_halves.reshape(len(p),-1,3).float().contiguous()
        d=torch.empty(c.shape[:2],device=p.device);g=torch.empty_like(c);w=torch.empty_like(c)
        wp.launch(overlap,dim=c.shape[:2],inputs=[wp.from_torch(p,dtype=wp.vec3d),wp.from_torch(q,dtype=wp.vec4),wp.from_torch(c,dtype=wp.vec3),wp.from_torch(h,dtype=wp.vec3),wp.vec4(*local_axes),wp.from_torch(self.owners,dtype=wp.int64),len(p)//len(self.owners),self.meshes,self.mesh_low,self.mesh_high,self.origins,self.turns,wp.from_torch(self.centers,dtype=wp.vec3d),wp.from_torch(self.axes,dtype=wp.mat33),wp.from_torch(self.half,dtype=wp.vec3),wp.from_torch(d),wp.from_torch(g,dtype=wp.vec3),wp.from_torch(w,dtype=wp.vec3)],device=str(p.device),stream=wp.stream_from_torch(torch.cuda.current_stream(p.device)))
        return d.reshape(shape),g.reshape(*shape,3),w.reshape(*shape,3)
