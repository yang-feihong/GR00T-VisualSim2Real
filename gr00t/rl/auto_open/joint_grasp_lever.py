"""Measured lever surface samples for contact planning against real CAD."""
import hashlib
import numpy as np
import torch
import warp as wp
from gr00t.rl.auto_open.joint_grasp import SolidCollection,solid_penetration,contact_query_pivot


@wp.func
def _tcp_point(point:wp.vec3,offset:wp.vec3,turn:wp.vec4):
    return offset+wp.quat_rotate(wp.quat(turn[1],turn[2],turn[3],turn[0]),point)


@wp.kernel
def _surface_point_gaps(points:wp.array(dtype=wp.vec3),lengths:wp.array(dtype=wp.int32),width:int,
                        owners:wp.array(dtype=wp.int64),offsets:wp.array(dtype=wp.vec3),turns:wp.array(dtype=wp.vec4),
                        moving:wp.array(dtype=wp.vec4),pivot:wp.vec3,fixed_mesh:wp.uint64,moving_mesh:wp.uint64,
                        fixed_low:wp.vec3,fixed_high:wp.vec3,moving_low:wp.vec3,moving_high:wp.vec3,
                        cap:float,values:wp.array3d(dtype=float),solids:SolidCollection,side:int):
    row,point=wp.tid();owner=int(owners[row])
    distance=cap
    if point<lengths[owner]:
        local=_tcp_point(points[owner*width+point],offsets[row],turns[row])
        mesh=fixed_mesh;lo=fixed_low;hi=fixed_high
        if side==1:
            q=moving[row]
            local=wp.quat_rotate_inv(wp.quat(q[1],q[2],q[3],q[0]),local-pivot)
            mesh=moving_mesh;lo=moving_low;hi=moving_high
        delta=wp.max(wp.max(lo-local,local-hi),wp.vec3(0.))
        if wp.length_sq(delta)<=cap*cap:
            query=wp.mesh_query_point_sign_normal(mesh,local,2.)
            if query.result:
                nearest=wp.mesh_eval_position(mesh,query.face,query.u,query.v)
                distance=wp.min(cap,wp.length(local-nearest))
                if wp.length_sq(delta)==0.:
                    depth=solid_penetration(solids,local)
                    if depth<0.:distance=depth
    values[row,point,side]=distance


@wp.kernel
def _resolve_surface_contacts(points:wp.array(dtype=wp.vec3),width:int,owners:wp.array(dtype=wp.int64),
                              offsets:wp.array(dtype=wp.vec3),turns:wp.array(dtype=wp.vec4),moving:wp.array(dtype=wp.vec4),
                              pivot:wp.vec3,fixed_mesh:wp.uint64,moving_mesh:wp.uint64,
                              indices:wp.array2d(dtype=wp.int64),distances:wp.array2d(dtype=float),cap:float,
                              normals:wp.array2d(dtype=wp.vec3),contacts:wp.array2d(dtype=wp.vec3)):
    row,side=wp.tid();index=int(indices[row,side])
    local=_tcp_point(points[int(owners[row])*width+index],offsets[row],turns[row])
    contacts[row,side]=local
    normals[row,side]=wp.vec3(0.)
    if distances[row,side]>=cap:return
    mesh=fixed_mesh;position=local
    q=moving[row];rotation=wp.quat(q[1],q[2],q[3],q[0])
    if side==1:
        mesh=moving_mesh;position=wp.quat_rotate_inv(rotation,local-pivot)
    query=wp.mesh_query_point_sign_normal(mesh,position,2.)
    if query.result:
        a=wp.mesh_eval_position(mesh,query.face,1.,0.)
        b=wp.mesh_eval_position(mesh,query.face,0.,1.)
        c=wp.mesh_eval_position(mesh,query.face,0.,0.)
        normal=wp.normalize(wp.cross(b-a,c-a))
        if side==1:normal=wp.quat_rotate(rotation,normal)
        normals[row,side]=normal

from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.motion_math import _quat_conjugate


class LeverSurfaces:
    def __init__(self,clouds,handle_body_index,device):
        self.handle_body_index=handle_body_index
        maximum=max(map(len,clouds));self.points=torch.zeros((len(clouds),maximum,3),device=device,dtype=torch.float64)
        self.length=torch.tensor([len(p) for p in clouds],device=device,dtype=torch.long)
        for row,p in enumerate(clouds):self.points[row,:len(p)]=torch.as_tensor(p,device=device)
        self.mask=torch.arange(maximum,device=device)[None]<self.length[:,None]


    @classmethod
    def from_env(cls,env,controllers,state,geometry):
        from gr00t.rl.auto_open.geometry import _resolved_door_prim_path
        from gr00t.rl.auto_open.handle_surfaces import selected_handle_surface_paths, read_handle_surfaces
        stage=env.sim.stage;clouds=[];lookup={};surfaces=[];surface_paths=[];sample_cache={}
        for row,c in enumerate(controllers):
            root=_resolved_door_prim_path(env,row)
            paths=selected_handle_surface_paths(stage,root,c.robot_side,c.handle_collider_path)
            key=tuple(paths)
            if key not in lookup:
                lookup[key]=read_handle_surfaces(stage,paths,root+'/door_handle',sample_cache=sample_cache)
            cloud,triangles=lookup[key]
            clouds.append(cloud)
            surfaces.append(triangles)
            surface_paths.append(paths)
        obj=cls(clouds,geometry['handle_body_idx'],env.device)
        obj.surface_paths=tuple(surface_paths)
        obj.set_root_target_surfaces(surfaces)
        obj.update(state)
        return obj

    def update(self,state):
        self.pose=state['door_body_state_w'][:,self.handle_body_index,:7].double()

    def set_root_target_surfaces(self,triangles_by_row):
        """Build target BVHs for the shared scene triangle-distance query."""
        from gr00t.rl.scene.scene_geometry import SceneGeometry
        lookup={};meshes=[]
        indices=torch.full((len(triangles_by_row),),-1,device=self.points.device,dtype=torch.long)
        for row,triangles in enumerate(triangles_by_row):
            if triangles is None:continue
            triangles=np.asarray(triangles,dtype=np.float32)
            key=hashlib.sha256(triangles.tobytes()).digest()
            if key not in lookup:
                lookup[key]=len(meshes)
                points=torch.as_tensor(triangles,device=self.points.device).reshape(-1,3)
                faces=torch.arange(len(points),device=self.points.device).reshape(-1,3)
                meshes.append(SceneGeometry(points,faces,device=str(self.points.device)))
            indices[row]=lookup[key]
        self.root_target_meshes=meshes;self.root_target_indices=indices
        triangles=[mesh.points[mesh.faces.long()].reshape(-1,3,3).double() for mesh in meshes]
        width=max(len(value) for value in triangles)
        self.capture_triangles=self.points.new_zeros((len(meshes),width,3,3))
        self.capture_triangle_mask=torch.zeros((len(meshes),width),device=self.points.device,dtype=torch.bool)
        for i,value in enumerate(triangles):
            self.capture_triangles[i,:len(value)]=value
            self.capture_triangle_mask[i,:len(value)]=True

    def root_target_geometry(self,rows):
        """Keep original mesh triangles, shared BVHs and selected lever poses."""
        from gr00t.rl.scene.batched_geometry import BatchedSceneGeometry
        indices=self.root_target_indices[rows]
        if (indices<0).any():raise ValueError('Missing selected-lever triangle geometry')
        return BatchedSceneGeometry(self.root_target_meshes,indices,
            self.pose.new_zeros((len(rows),3)).float(),self.pose[rows,3:7].float())

    def gaps(self,rows,model,positions,orientations,angles,*,return_points=False,maximum_distance=2.0,distance_gradients=False):
        return self._query_gaps(rows,model,positions,orientations,angles,
            return_points=return_points,maximum_distance=maximum_distance,distance_gradients=distance_gradients)

    def moving_gap(self,rows,model,positions,orientations,angles,*,maximum_distance=2.0):
        """Same signed moving-jaw distance; skip unused fixed and normal queries."""
        return self._query_gaps(rows,model,positions,orientations,angles,
            maximum_distance=maximum_distance,moving_only=True)[1]

    def _query_gaps(self,rows,model,positions,orientations,angles,*,return_points=False,maximum_distance=2.0,moving_only=False,distance_gradients=False):
        """Signed physical contact distances and original surface normals."""
        if not hasattr(self,'_query_points'):
            self._query_points=self.points.float().reshape(-1,3).contiguous()
            self._query_lengths=self.length.int().contiguous()
        width=self.points.shape[1];chunk=max(1,1048576//width)
        output=[positions.new_empty(len(rows)) for _ in range(2)]+[positions.new_empty((len(rows),3)) for _ in range(2)]
        if return_points:output.append(positions.new_empty((len(rows),2,3)))
        def bounds(mesh):
            if not hasattr(mesh,'_query_bounds'):
                mesh._query_bounds=(wp.vec3(*mesh.vertices.amin(0).tolist()),wp.vec3(*mesh.vertices.amax(0).tolist()))
            return mesh._query_bounds
        fixed_bounds=bounds(model.fixed);moving_bounds=bounds(model.moving)
        pivot=contact_query_pivot(model)
        query_stream=wp.stream_from_torch(torch.cuda.current_stream(positions.device)) if positions.is_cuda else None
        for begin in range(0,len(rows),chunk):
            end=min(begin+chunk,len(rows));owners=rows[begin:end].long().contiguous()
            pose=self.pose[owners];inverse=_quat_conjugate(orientations[begin:end])
            offsets=rotate(inverse,pose[:,:3]-positions[begin:end]).float().contiguous()
            from gr00t.rl.robot_control.motion_math import _quat_multiply
            turns=_quat_multiply(inverse,pose[:,3:7]).float().contiguous()
            moving=model.moving_pose(angles[begin:end]).float().contiguous()
            values=torch.empty((len(owners),width,2),device=positions.device,dtype=torch.float32)
            common=[wp.from_torch(self._query_points,dtype=wp.vec3),wp.from_torch(self._query_lengths),width,
                    wp.from_torch(owners),wp.from_torch(offsets,dtype=wp.vec3),wp.from_torch(turns,dtype=wp.vec4),
                    wp.from_torch(moving,dtype=wp.vec4),pivot,model.fixed.mesh.id,model.moving.mesh.id]
            for side,mesh in ((1,model.moving),) if moving_only else enumerate((model.fixed,model.moving)):
                args=[*common,*fixed_bounds,*moving_bounds,maximum_distance,wp.from_torch(values),mesh.solids,side]
                wp.launch(_surface_point_gaps,
                    dim=values.shape[:2],inputs=args,device=str(positions.device),stream=query_stream)
            if moving_only:
                output[1][begin:end]=values[:,:,1].amin(1)
                continue
            distance,indices=values.min(1)
            normals=torch.empty((len(owners),2,3),device=positions.device,dtype=torch.float32)
            contacts=torch.empty_like(normals)
            resolver=_resolve_surface_contacts
            resolve_inputs=[common[0],width,*common[3:]]
            if distance_gradients:
                from .grasp_distance_gradients import resolve_distance_contacts
                resolver=resolve_distance_contacts
                resolve_inputs += [model.fixed.solids,model.moving.solids]
            resolve_inputs += [wp.from_torch(indices),wp.from_torch(distance),maximum_distance,wp.from_torch(normals,dtype=wp.vec3),wp.from_torch(contacts,dtype=wp.vec3)]
            wp.launch(resolver,dim=(len(owners),2),inputs=resolve_inputs,device=str(positions.device),stream=query_stream)
            output[0][begin:end]=distance[:,0];output[1][begin:end]=distance[:,1]
            output[2][begin:end]=normals[:,0];output[3][begin:end]=normals[:,1]
            if return_points:output[4][begin:end]=contacts
        return tuple(output)

    def align_height_and_close(self,rows,model,positions,orientations,q_open,q_closed):
        """Solve the contact features at fixed lateral position and orientation.

        The fixed-jaw distance solves height. Moving-jaw closure reuses the
        same handle coordinates and preserves negative distances in solids.
        """
        p=positions.clone();q=orientations;inverse=_quat_conjugate(q)
        pose=self.pose[rows]
        world=pose[:,None,:3]+rotate(pose[:,None,3:7],self.points[rows])
        local=rotate(inverse[:,None],world-p[:,None])
        mask=self.mask[rows]
        has_points=mask.any(-1)
        own=torch.arange(len(rows),device=rows.device)
        for _ in range(4):
            distance,normals=model.fixed.query(local,maximum_distance=.02)
            distance=torch.where(mask,distance,torch.inf)
            index=distance.argmin(-1);gap=distance[own,index]
            normal=normals[own,index]
            direction=rotate(q,normal)[:,2]
            height_ok=direction.abs()>.2
            step=gap/torch.where(height_ok,direction,torch.ones_like(direction))
            p[:,2]+=step
            delta=torch.zeros_like(p);delta[:,2]=step
            local-=rotate(inverse,delta)[:,None]
        angle,closing=self._close_local(rows,model,local,q_open,q_closed)
        # Contact features can change during height fitting. Judge the last
        # feature, not transient normals; callers check the resulting contact
        # gaps, opposing surfaces and complete path separately.
        return p,angle,has_points&height_ok&closing

    def close_at_pose(self,rows,model,positions,orientations,q_open,q_closed):
        """Solve aperture at the final position without moving its EE target."""
        pose=self.pose[rows]
        relative=pose[:,None,:3]-positions[:,None]+rotate(pose[:,None,3:7],self.points[rows])
        local=rotate(_quat_conjugate(orientations)[:,None],relative)
        return self._close_local(rows,model,local,q_open,q_closed)

    def _close_local(self,rows,model,local,q_open,q_closed):
        mask=self.mask[rows]
        def moving_gap(angle):
            mq=model.moving_pose(angle)
            point=rotate(_quat_conjugate(mq)[:,None],local-model.pivot)
            gap,_=model.moving.query(point,maximum_distance=.004)
            return torch.where(mask,gap,torch.inf).amin(-1)
        low=q_open.clone();high=q_closed.clone()
        opened=moving_gap(low);closed=moving_gap(high)
        for _ in range(10):
            mid=(low+high)/2
            gap=moving_gap(mid)
            low=torch.where(gap>0,mid,low);high=torch.where(gap>0,high,mid)
        # A thin handle may never stop closure. Keep the exact fully closed
        # goal; endpoint containment is checked separately, not assumed here.
        return torch.where(closed>0,q_closed,(low+high)/2),opened>.001
