"""Passive joint EE/aperture grasp planning using measured collision meshes.

The base is frozen. Seven lateral endpoints are solved from contact geometry;
other geometry is queried through scene obstacles.
Runtime force feedback is separate from this geometric prediction.
"""
from dataclasses import dataclass
from functools import lru_cache
import torch

from gr00t.rl.robot_control.precision import planning_precision, published_tensor
import warp as wp
from gr00t.rl.robot_control.motion_math import (
    _quat_conjugate, _quat_multiply, _axis_angle_quat,
)


def contact_pair_geometry(points, fixed_normal, moving_normal):
    """Check a real contact pair in the TCP frame, without a fitted lever center.

    Jaw surface normals point into the space between the fingers. The two
    points may lie at different axial locations on an irregular handle.
    """
    separation = points[..., 1, :] - points[..., 0, :]
    opposed = (
        torch.isfinite(points).all(dim=(-1, -2))
        & ((separation * fixed_normal).sum(-1) > 0)
        & ((separation * moving_normal).sum(-1) < 0)
    )
    clamping = (
        (fixed_normal[..., 0].abs() < .65)
        & (moving_normal[..., 0].abs() < .65)
        & ((fixed_normal * moving_normal).sum(-1) < -.7)
    )
    return opposed, clamping


def contact_depth_margin(model, points, angles):
    """Smallest contact-to-root/lip depth reserve on the authored jaw surfaces.

    Points and the fixed jaw are expressed in TCP coordinates. Moving-jaw
    bounds follow its actual aperture, so the reserve describes both contacts
    rather than the center of the handle's enclosing capsule.
    """
    fixed = model.fixed_triangles[..., 0]
    moving = rotate(
        model.moving_pose(angles)[..., None, :],
        model.moving_triangles.reshape(-1, 3),
    ) + model.pivot
    fixed_x, moving_x = points[..., 0, 0], points[..., 1, 0]
    fixed_margin = torch.minimum(fixed_x - fixed.amin(), fixed.amax() - fixed_x)
    moving_margin = torch.minimum(
        moving_x - moving[..., 0].amin(-1),
        moving[..., 0].amax(-1) - moving_x,
    )
    return torch.minimum(fixed_margin, moving_margin)


def rank_grasp_endpoints(normal_position, travel, eligible):
    """Prefer farther insertion toward the panel; use travel only to break ties.

    The door normal points toward the robot, so smaller normal coordinates
    correspond to farther-forward endpoints. Geometry admission is separate.
    """
    depth=torch.where(eligible&torch.isfinite(normal_position),normal_position,torch.inf)
    distance=torch.nan_to_num(travel,nan=torch.inf)
    index=torch.arange(depth.shape[-1],device=depth.device)
    earlier=index[None,:]<index[:,None]
    before=(depth[...,None,:]<depth[..., :,None])
    tie=depth[...,None,:]==depth[..., :,None]
    before |= tie&((distance[...,None,:]<distance[..., :,None])|
                   ((distance[...,None,:]==distance[..., :,None])&earlier))
    rank=before.sum(-1)
    order=torch.empty_like(rank)
    return order.scatter(-1,rank,index.expand_as(rank))



@wp.struct
class SolidCollection:
    meshes: wp.array(dtype=wp.uint64)
    lower: wp.array(dtype=wp.vec3)
    upper: wp.array(dtype=wp.vec3)
    convex: wp.array(dtype=wp.int32)


@wp.func
def solid_penetration(solids:SolidCollection,p:wp.vec3):
    """Signed interior distance to the union of authored connected solids."""
    depth=float(0.)
    for i in range(solids.meshes.shape[0]):
        low=solids.lower[i];high=solids.upper[i]
        if p[0]>=low[0] and p[0]<=high[0] and p[1]>=low[1] and p[1]<=high[1] and p[2]>=low[2] and p[2]<=high[2]:
            query=wp.mesh_query_point_sign_normal(solids.meshes[i],p,2.)
            if solids.convex[i]==0:
                query=wp.mesh_query_point_sign_winding_number(solids.meshes[i],p,2.)
            if query.result and query.sign<0.:
                nearest=wp.mesh_eval_position(solids.meshes[i],query.face,query.u,query.v)
                depth=wp.min(depth,-wp.length(p-nearest))
    return depth


@wp.kernel
def _distance_kernel(mesh: wp.uint64, points: wp.array(dtype=wp.vec3),
                     distance: wp.array(dtype=float), normals: wp.array(dtype=wp.vec3),
                     lower: wp.vec3, upper: wp.vec3, cap: float, solids: SolidCollection):
    i = wp.tid()
    p = points[i]
    distance[i] = cap
    normals[i] = wp.vec3(0.0, 0.0, 0.0)
    delta = wp.max(wp.max(lower-p, p-upper), wp.vec3(0.0))
    if wp.length_sq(delta) > cap*cap:
        return
    # Query deeply enough to retain negative distances inside a solid.
    query = wp.mesh_query_point_sign_normal(mesh, p, 2.0)
    if query.result:
        nearest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        distance[i] = wp.min(cap, wp.length(p-nearest))
        if wp.length_sq(delta)==0.:
            depth=solid_penetration(solids,p)
            if depth<0.:distance[i]=depth
        a = wp.mesh_eval_position(mesh, query.face, 1.0, 0.0)
        b = wp.mesh_eval_position(mesh, query.face, 0.0, 1.0)
        c = wp.mesh_eval_position(mesh, query.face, 0.0, 0.0)
        normals[i] = wp.normalize(wp.cross(b-a, c-a))


@wp.func
def _mesh_sample(mesh:wp.uint64,p:wp.vec3):
    distance=float(2.);normal=wp.vec3(0.)
    query=wp.mesh_query_point_sign_normal(mesh,p,2.)
    if query.result:
        nearest=wp.mesh_eval_position(mesh,query.face,query.u,query.v)
        distance=wp.length(p-nearest)*query.sign
        a=wp.mesh_eval_position(mesh,query.face,1.,0.)
        b=wp.mesh_eval_position(mesh,query.face,0.,1.)
        c=wp.mesh_eval_position(mesh,query.face,0.,0.)
        normal=wp.normalize(wp.cross(b-a,c-a))
    return distance,normal


@wp.kernel
def _capsule_axis_gaps(centers:wp.array(dtype=wp.vec3),axes:wp.array(dtype=wp.vec3),
                       halves:wp.array(dtype=float),radii:wp.array(dtype=float),moving:wp.array(dtype=wp.vec4),
                       pivot:wp.vec3,fixed_mesh:wp.uint64,moving_mesh:wp.uint64,
                       gaps:wp.array2d(dtype=float),normals:wp.array2d(dtype=wp.vec3)):
    row,side=wp.tid();center=centers[row];axis=axes[row];mesh=fixed_mesh
    q=moving[row];rotation=wp.quat(q[1],q[2],q[3],q[0])
    if side==1:
        center=wp.quat_rotate_inv(rotation,center-pivot);axis=wp.quat_rotate_inv(rotation,axis);mesh=moving_mesh
    best=float(1.e10);normal=wp.vec3(0.);index=int(0)
    for i in range(9):
        point=center+axis*(halves[row]*(float(i)*.25-1.))
        distance,n=_mesh_sample(mesh,point)
        if distance<best:best=distance;normal=n;index=i
    lo=(float(wp.max(0,index-1))*.25-1.)*halves[row]
    hi=(float(wp.min(8,index+1))*.25-1.)*halves[row]
    for iteration in range(16):
        left=(2.*lo+hi)/3.;right=(lo+2.*hi)/3.
        a,_=_mesh_sample(mesh,center+axis*left)
        b,_=_mesh_sample(mesh,center+axis*right)
        if a<=b:hi=right
        else:lo=left
    distance,n=_mesh_sample(mesh,center+axis*((lo+hi)*.5))
    if distance<best:best=distance;normal=n
    if side==1:normal=wp.quat_rotate(rotation,normal)
    gaps[row,side]=best-radii[row];normals[row,side]=normal


class MeshDistance:
    def __init__(self, triangles, device):
        wp.init()
        self.vertices = torch.as_tensor(triangles, device=device, dtype=torch.float32).reshape(-1,3).contiguous()
        self.indices = torch.arange(len(self.vertices), device=device, dtype=torch.int32)
        self.mesh = wp.Mesh(points=wp.from_torch(self.vertices, dtype=wp.vec3), indices=wp.from_torch(self.indices))
        self.device=self.vertices.device
        self._prepare_solids()

    def _prepare_solids(self):
        import numpy as np
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import ConvexHull, QhullError
        tri=self.vertices.detach().cpu().numpy().reshape(-1,3,3)
        vertices,index=np.unique(tri.reshape(-1,3),axis=0,return_inverse=True)
        index=index.reshape(-1,3)
        a=index.reshape(-1);b=index[:,[1,2,0]].reshape(-1)
        graph=coo_matrix((np.ones(len(a)),(a,b)),shape=(len(vertices),len(vertices)))
        count,labels=connected_components(graph,directed=False)
        self._solid_storage=[];ids=[];lower=[];upper=[];convex=[]
        for component in range(count):
            faces=tri[labels[index[:,0]]==component]
            points=vertices[labels==component]
            is_convex=False
            if len(points)>=4:
                try:
                    hull=ConvexHull(points)
                    # A convex component has every authored face on its hull.
                    mid=faces.mean(1)
                    distance=np.full(len(mid),-np.inf)
                    for start in range(0,len(hull.equations),128):
                        plane=hull.equations[start:start+128]
                        distance=np.maximum(distance,(mid@plane[:,:3].T+plane[:,3]).max(-1))
                    is_convex=bool((distance>=-1e-7).all())
                except QhullError:
                    pass
            fv=torch.as_tensor(faces.reshape(-1,3).copy(),device=self.device,dtype=torch.float32)
            fi=torch.arange(len(fv),device=self.device,dtype=torch.int32)
            mesh=wp.Mesh(points=wp.from_torch(fv,dtype=wp.vec3),indices=wp.from_torch(fi),support_winding_number=True)
            self._solid_storage.append((fv,fi,mesh));ids.append(mesh.id)
            lower.append(points.min(0));upper.append(points.max(0));convex.append(int(is_convex))
        self._solid_arrays=(wp.array(ids,dtype=wp.uint64,device=str(self.device)),
            wp.array(np.asarray(lower),dtype=wp.vec3,device=str(self.device)),
            wp.array(np.asarray(upper),dtype=wp.vec3,device=str(self.device)),
            wp.array(convex,dtype=wp.int32,device=str(self.device)))
        self.solids=SolidCollection()
        self.solids.meshes,self.solids.lower,self.solids.upper,self.solids.convex=self._solid_arrays

    def query(self, points, maximum_distance=2.0):
        shape = points.shape[:-1]
        p = points.float().reshape(-1,3).contiguous()
        d = torch.empty(len(p),device=p.device,dtype=torch.float32)
        n = torch.empty_like(p)
        if not hasattr(self, '_query_bounds'):
            self._query_bounds = (wp.vec3(*self.vertices.amin(0).tolist()),
                                  wp.vec3(*self.vertices.amax(0).tolist()))
        wp.launch(_distance_kernel,dim=len(p),inputs=[self.mesh.id,wp.from_torch(p,dtype=wp.vec3),wp.from_torch(d),wp.from_torch(n,dtype=wp.vec3),*self._query_bounds,maximum_distance,self.solids],device=str(p.device))
        return d.reshape(shape).to(points.dtype), n.reshape(*shape,3).to(points.dtype)


from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate


@lru_cache(maxsize=8)
def _prepare_grasp_kernels(device):
    """Prepare immutable robot geometry and planning kernels with the model."""
    import importlib
    from gr00t.rl.pick.root_clearance import root_surface_triangles
    from gr00t.rl.robot_control.kinematics import _arm_offset_tensors
    root_surface_triangles(device)
    _arm_offset_tensors(torch.float64,torch.device(device))
    importlib.import_module('gr00t.rl.robot_control.execution')
    importlib.import_module('gr00t.rl.robot_control.pose_planning')
    importlib.import_module('legged_gym.utils.ee_steady_inverse_gpu')
    modules=(__name__,'gr00t.rl.auto_open.joint_grasp_lever',
             'gr00t.rl.auto_open.joint_grasp_endpoint','gr00t.rl.pick.root_clearance',
             'gr00t.rl.robot_control.triangle_collision',
             'legged_gym.utils.ee_steady_inverse_kernel')
    for name in modules:
        module=importlib.import_module(name)
        wp.load_module(module=module,device=device)

    # Activate the shared FK backend once with the robot geometry, without
    # solving or caching any task endpoint or trajectory.
    from gr00t.rl.robot_control.kinematics import b2z1_gripper_pose_and_jacobian
    base=torch.zeros((1,3),device=device,dtype=torch.float64)
    base_q=base.new_tensor([[0.,0.,0.,1.]])
    b2z1_gripper_pose_and_jacobian(base,base_q,base.new_zeros((1,6)))


class GripperContactModel:
    """Rigid fixed surfaces and a revolute moving jaw in TCP coordinates."""
    def __init__(self, fixed_triangles, moving_triangles, pivot, moving_q, reference_angle,
                 fixed_parts, moving_parts, device, full_fixed_triangles=None, full_moving_triangles=None):
        self.device = torch.device(device)
        self.fixed_triangles = torch.as_tensor(fixed_triangles,device=device,dtype=torch.float64)
        self.moving_triangles = torch.as_tensor(moving_triangles,device=device,dtype=torch.float64)
        self.fixed = MeshDistance(fixed_triangles if full_fixed_triangles is None else full_fixed_triangles,device)
        self.moving = MeshDistance(moving_triangles if full_moving_triangles is None else full_moving_triangles,device)
        self.device = self.fixed.vertices.device
        self.pivot = torch.as_tensor(pivot,device=device,dtype=torch.float64)
        self.moving_q = torch.as_tensor(moving_q,device=device,dtype=torch.float64)
        self.reference_angle = float(reference_angle)
        self.fixed_parts=[torch.as_tensor(p,device=device,dtype=torch.float64) for p in fixed_parts]
        self.moving_parts=[torch.as_tensor(p,device=device,dtype=torch.float64) for p in moving_parts]
        signs=self.pivot.new_tensor([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        def corners(parts):
            values=[]
            for part in parts:
                low,high=part.amin(0),part.amax(0)
                values.append((low+high)/2+signs*(high-low)/2)
            return torch.stack(values)
        self.fixed_box_corners=corners(self.fixed_parts)
        self.moving_box_corners=corners(self.moving_parts)
        self.axis=self.pivot.new_tensor([0.,1.,0.])
        _prepare_grasp_kernels(str(self.device))
        from gr00t.rl.auto_open.joint_grasp_endpoint import _endpoint_tip_boxes
        _endpoint_tip_boxes(self)
        cross=torch.cross(self.fixed_triangles[:,1]-self.fixed_triangles[:,0],self.fixed_triangles[:,2]-self.fixed_triangles[:,0],dim=-1)
        inward=cross[:,2]/cross.norm(dim=-1).clamp_min(1e-12)>.9
        self.fixed_inward_plane=torch.where(inward[:,None],self.fixed_triangles[...,2],-torch.inf).amax()

    @classmethod
    def from_state(cls,state,geometry,cache,row=0):
        p=state['ee_pos'][row].double();q=state['ee_orn'][row].double();inverse=_quat_conjugate(q)
        def body_local(name,points):
            body=state['robot_body_state_w'][row,cache[name+'_body_idx'],:7].double()
            pts=torch.as_tensor(points,device=p.device,dtype=torch.float64)
            return rotate(inverse,rotate(body[3:7],pts)+body[:3]-p)
        f=geometry['fixed_finger'];m=geometry['moving_finger']
        fixed_tri=body_local('fixed',f.triangles_body)
        body=state['robot_body_state_w'][row,cache['moving_body_idx'],:7].double()
        pivot=rotate(inverse,body[:3]-p);mq=_quat_multiply(inverse,body[3:7])
        fixed_parts=[body_local('fixed',part) for part in f.convex_parts_body]
        full_fixed=geometry.get('fixed_contact_surfaces',f)
        full_moving=geometry.get('moving_contact_surfaces',m)
        # A separate bound for the proximal body complements individual jaw
        # parts. Target-lever distances use complete contact-body meshes.
        if full_fixed is not f:fixed_parts.append(body_local('fixed',full_fixed.points_body))
        # Preserve wrist/TCP colliders when present, in addition to the two jaws.
        for name,body_key in [('wrist','fixed'),('tcp','tcp')]:
            if name in geometry:
                fixed_parts.extend(body_local(body_key,part) for part in geometry[name].convex_parts_body)
        return cls(fixed_tri,m.triangles_body,pivot,mq,state['gripper_position'][row,0],fixed_parts,[full_moving.points_body],p.device,full_fixed_triangles=body_local('fixed',full_fixed.triangles_body),full_moving_triangles=full_moving.triangles_body)

    def moving_pose(self,angles):
        axis=self.axis.expand(*angles.shape,3)
        return _quat_multiply(self.moving_q.expand(*angles.shape,4),_axis_angle_quat(axis,angles-self.reference_angle))

    def distances(self,centers,axis,half,radius,angles):
        """Existing finite-capsule prefilter, fused into one device kernel."""
        shape=angles.shape
        def vec(value):return wp.from_torch(value.float().reshape(-1,3).contiguous(),dtype=wp.vec3)
        moving=self.moving_pose(angles).float().reshape(-1,4).contiguous()
        gaps=torch.empty((*shape,2),device=angles.device,dtype=torch.float32)
        normals=torch.empty((*shape,2,3),device=angles.device,dtype=torch.float32)
        wp.launch(_capsule_axis_gaps,dim=(angles.numel(),2),inputs=[vec(centers),vec(axis),wp.from_torch(half.float().reshape(-1).contiguous()),wp.from_torch(radius.float().reshape(-1).contiguous()),wp.from_torch(moving,dtype=wp.vec4),wp.vec3(*self.pivot.tolist()),self.fixed.mesh.id,self.moving.mesh.id,wp.from_torch(gaps.reshape(-1,2)),wp.from_torch(normals.reshape(-1,2,3),dtype=wp.vec3)],device=str(angles.device))
        return gaps[...,0].to(centers.dtype),gaps[...,1].to(centers.dtype),normals[...,0,:].to(centers.dtype),normals[...,1,:].to(centers.dtype)

    def boxes(self,angles):
        """Transform immutable per-part bounds without recomputing CAD extrema."""
        fixed=self.fixed_box_corners.expand(*angles.shape,-1,8,3)
        moving=rotate(self.moving_pose(angles)[...,None,None,:],self.moving_box_corners)+self.pivot
        return torch.cat((fixed,moving),-3)



@dataclass
class JointGraspPlan:
    positions: torch.Tensor
    orientations: torch.Tensor
    apertures: torch.Tensor
    lengths: torch.Tensor
    valid: torch.Tensor
    diagnostics: dict


@planning_precision
def world_boxes(model,positions,orientations,angles):
    local=model.boxes(angles)
    return positions[...,None,None,:]+rotate(orientations[...,None,None,:],local)


def _trajectory_geometry_chunk(model,scene,rows,positions,orientations,angles,center,axis,half,radius,margin=.003,lever=None):
    """Predict environmental clearance and unintended lever penetration."""
    n,t=angles.shape
    boxes=world_boxes(model,positions,orientations,angles)
    clear=scene.clear(rows[:,None].expand(n,t).reshape(-1),boxes.reshape(n*t,-1,8,3),positions.new_full((3,),margin)).all(-1).reshape(n,t)
    if lever is None:raise ValueError('Joint grasp paths require selected-handle geometry')
    inverse=_quat_conjugate(orientations)
    local_center=rotate(inverse,center[:,None]-positions)
    direction=rotate(inverse,axis[:,None])
    bound=lever.bound_radius[rows]
    fg,mg,fn,mn=model.distances(local_center,direction,half[:,None].expand_as(angles),bound[:,None].expand_as(angles),angles)
    near=(fg<.002)|(mg<.002)
    own,time=torch.where(near)
    if len(own):
        real=lever.gaps(rows[own],model,positions[own,time],orientations[own,time],angles[own,time],maximum_distance=.003)
        fg[own,time],mg[own,time],fn[own,time],mn[own,time]=real

    contact_ok=(fg>=-.0005)&(mg>=-.0005)
    # Near contacts must be on opposing clamping surfaces, never on the axial backstop.
    contact_ok &= (fg>.001)|(fn[...,0].abs()<.65)
    contact_ok &= (mg>.001)|(mn[...,0].abs()<.65)
    return clear&contact_ok,dict(scene_clear=clear,fixed_gap=fg,moving_gap=mg,fixed_normal=fn,moving_normal=mn)


@planning_precision
def trajectory_geometry(model,scene,rows,positions,orientations,angles,center,axis,half,radius,margin=.003,lever=None,query_mask=None):
    """Check requested samples; a mask reuses certified endpoints and padding."""
    if query_mask is not None:
        if query_mask.shape!=angles.shape or query_mask.dtype!=torch.bool:
            raise ValueError('Geometry query mask must match the trajectory samples')
        owner,time=torch.where(query_mask)
        good=torch.ones_like(query_mask);records={}
        for begin in range(0,len(owner),8192):
            own=owner[begin:begin+8192];step=time[begin:begin+8192]
            clear,checks=_trajectory_geometry_chunk(model,scene,rows[own],positions[own,step,None],orientations[own,step,None],angles[own,step,None],center[own],axis[own],half[own],radius[own],margin,lever)
            good[own,step]=clear[:,0]
            for key,value in checks.items():
                if key not in records:
                    records[key]=torch.ones((*angles.shape,*value.shape[2:]),device=value.device,dtype=value.dtype) if value.dtype==torch.bool else value.new_zeros((*angles.shape,*value.shape[2:]))
                records[key][own,step]=value[:,0]
        return good,records
    values=[];records={}
    for begin in range(0,len(rows),256):
        end=min(begin+256,len(rows))
        good,diagnostics=_trajectory_geometry_chunk(model,scene,rows[begin:end],positions[begin:end],orientations[begin:end],angles[begin:end],center[begin:end],axis[begin:end],half[begin:end],radius[begin:end],margin,lever)
        values.append(good)
        for key,value in diagnostics.items():records.setdefault(key,[]).append(value)
    return torch.cat(values),{k:torch.cat(v) for k,v in records.items()}




def lever_end_reserves(model,center,position,orientation,free_axis,half,radius):
    """Measure handle-root/free-end reserve at an EE endpoint."""
    inverse=_quat_conjugate(orientation)
    local_center=rotate(inverse,center-position)
    local_free=rotate(inverse,free_axis)
    sign=torch.where(local_free[...,1]>=0,1.,-1.)
    jaw_y=torch.cat((model.fixed_triangles[...,1].reshape(-1),
                     model.moving_triangles[...,1].reshape(-1)+model.pivot[1]))
    a=(jaw_y.amin()-local_center[...,1])*sign
    b=(jaw_y.amax()-local_center[...,1])*sign
    return half+radius+torch.minimum(a,b),half+radius-torch.maximum(a,b)


@planning_precision
def plan_joint_grasp(state,rows,model,scene,center,axis,radius,half,q_open,q_closed,
                     end_orientation,joint_ids,joint_limits,capacity=1024,free_axis=None,lever=None,state_rows=None,control_dt=.02,*,door_normal,panel_body_index):
    """Plan fixed EE/aperture references and check their IK reachability.

    A small finite bank of coupled closure schedules is searched. No schedule
    requires reaching the insertion endpoint before beginning closure.
    """
    from gr00t.rl.robot_control.pose_planning import solve_pose_grid
    from gr00t.rl.robot_control.execution import GRIPPER_COMMAND_MAX_SPEED_RAD_S
    if control_dt<=0:
        raise ValueError('Joint grasp control timestep must be positive')
    from gr00t.rl.robot_control.planning_geometry import _slerp
    # Scene owners can repeat while hypothetical starts occupy separate rows.
    state_rows=rows if state_rows is None else state_rows
    if state_rows.shape!=rows.shape:
        raise ValueError('State and scene owner indices must have matching shapes')
    # Continue the published target trajectory; measured state supplies IK seeds.
    start=state['ee_goal_cart_world'][state_rows].double()
    start_q=state['ee_goal_orn_quat_world'][state_rows].double()
    q0=state['gripper_command'][state_rows,0].double()
    from gr00t.rl.auto_open.joint_grasp_endpoint import solve_grasp_endpoints
    free=axis if free_axis is None else free_axis
    chosen,chosen_q,chosen_angle,eligible,tip_clearance,palm_clearance=solve_grasp_endpoints(
        model,scene,lever,rows,center,end_orientation.double(),free,half,radius,
        q_open,q_closed,door_normal,panel_body_index)
    n,k=eligible.shape
    endpoint_clear=eligible.clone()
    refined_contact_count=eligible.sum(-1)
    ix=torch.where(eligible.reshape(-1))[0]
    endpoint_reachable=torch.zeros_like(eligible)
    if len(ix):
        own=torch.arange(n,device=rows.device)[:,None].expand(n,k).reshape(-1)[ix]
        roots=state['root_states'][state_rows[own]].double()
        joints=state['dof_pos'][state_rows[own]][:,joint_ids].double()
        result=solve_pose_grid(chosen.reshape(-1,3)[ix,None],chosen_q.reshape(-1,4)[ix,None],
                              roots,joints,joint_limits.double())
        endpoint_reachable.reshape(-1)[ix]=(result.position_error.norm(dim=-1)[:,0]<=.004)&(result.orientation_error.norm(dim=-1)[:,0]<=1e-4)
    eligible &= endpoint_reachable
    reachable_endpoint_count=eligible.sum(-1)
    normal_position=(chosen*door_normal.double()[:,None]).sum(-1)
    travel=(chosen-start[:,None]).norm(dim=-1)
    ids=rank_grasp_endpoints(normal_position,travel,eligible)
    chosen=chosen.gather(1,ids[...,None].expand(n,k,3))
    chosen_q=chosen_q.gather(1,ids[...,None].expand(n,k,4))
    chosen_angle=chosen_angle.gather(1,ids)
    eligible=eligible.gather(1,ids)
    bumps=start.new_tensor([0.,-.015,.015]).repeat_interleave(3)
    schedules=start.new_tensor([.0,.25,.5]).repeat(3);s_count=len(schedules)
    n=len(rows)
    travel=(chosen-start[:,None]).norm(dim=-1)
    closure_travel=(chosen_angle-q0[:,None]).abs()
    maximum_step=min(GRIPPER_COMMAND_MAX_SPEED_RAD_S,0.5)*control_dt
    # Smoothstep peaks at 1.5; delaying closure compresses its active interval.
    closure_required=1.5*closure_travel[:,:,None]/(1-schedules[None,None,:])/maximum_step
    required=torch.maximum((travel[:,:,None]+2*bumps[None,None,:].abs())/.0015,closure_required)
    route_eligible=eligible[:,:,None]&(required<=capacity-1)
    route_lengths=(torch.ceil(torch.where(route_eligible,required,0.)).long()+1).clamp_min(min(128,capacity))
    t=int(route_lengths.max().item())
    fraction=(torch.arange(t,device=rows.device,dtype=torch.float64)[None,None,None]/(route_lengths[...,None]-1).clamp_min(1)).clamp_max(1)
    progress=fraction.square()*(3-2*fraction)
    positions=start[:,None,None,None]+progress[...,None]*(chosen-start[:,None])[:,:,None,None]
    closing_axis=start.new_tensor([0.,0.,1.]).expand(n,k,3)
    directions=rotate(chosen_q,closing_axis)
    positions += (torch.sin(torch.pi*progress)[...,None]
                  *bumps[None,None,:,None,None]*directions[:,:,None,None,:])
    positions=positions.reshape(-1,t,3)
    qs=_slerp(start_q[:,None,None,None].expand(n,k,s_count,t,4),chosen_q[:,:,None,None].expand(n,k,s_count,t,4),progress).reshape(-1,t,4)
    closure=((fraction-schedules[None,None,:,None])/(1-schedules[None,None,:,None])).clamp(0,1)
    closure=closure.square()*(3-2*closure)
    angles=(q0[:,None,None,None]+closure*(chosen_angle-q0[:,None])[:,:,None,None]).reshape(-1,t)
    # Candidate admission uses the actual command bank's float32 precision.
    positions=published_tensor(positions);qs=published_tensor(qs);angles=published_tensor(angles)
    # Preserve both boundary targets exactly in the command representation.
    positions[:,0]=published_tensor(start[:,None,None].expand(n,k,s_count,3).reshape(-1,3))
    qs[:,0]=published_tensor(start_q[:,None,None].expand(n,k,s_count,4).reshape(-1,4))
    angles[:,0]=published_tensor(q0[:,None,None].expand(n,k,s_count).reshape(-1))
    at_end=(fraction.reshape(-1,t)==1)
    positions=torch.where(at_end[...,None],chosen[:,:,None,None].expand(n,k,s_count,t,3).reshape(-1,t,3),positions)
    qs=torch.where(at_end[...,None],chosen_q[:,:,None,None].expand(n,k,s_count,t,4).reshape(-1,t,4),qs)
    angles=torch.where(at_end,chosen_angle[:,:,None,None].expand(n,k,s_count,t).reshape(-1,t),angles)
    route_owner=torch.arange(n,device=rows.device)[:,None,None].expand(n,k,s_count).reshape(-1)
    route_rows=rows[route_owner]
    valid_path=torch.zeros(n*k*s_count,device=rows.device,dtype=torch.bool)
    geometric_ok=torch.zeros_like(valid_path)
    route_final_gap=start.new_zeros((len(valid_path),2))
    # Check endpoints in the established rank order. Once an environment has
    # a valid route, lower-ranked endpoints cannot change its selected target.
    route_ids=torch.arange(n,device=rows.device)[:,None]*(k*s_count)+torch.arange(s_count,device=rows.device)[None]
    for endpoint in range(k):
        solved=valid_path.reshape(n,-1).any(-1)
        if solved.all():break
        pending=(route_ids+endpoint*s_count)[route_eligible[:,endpoint]&~solved[:,None]]
        if not len(pending):continue
        owner=route_owner[pending]
        clear,checks=trajectory_geometry(model,scene,route_rows[pending],positions[pending],qs[pending],angles[pending],center[owner],axis[owner],half[owner],radius[owner],lever=lever,query_mask=~at_end[pending])
        route_final_gap[pending]=torch.stack((checks['fixed_gap'][:,-1],checks['moving_gap'][:,-1]),-1)
        geometric_ok[pending]=clear.all(-1)&(route_final_gap[pending].abs()<=.0015).all(-1)
        pending=pending[geometric_ok[pending]]
        if not len(pending):continue
        owner=route_owner[pending]
        roots=state['root_states'][state_rows[owner]].double();joints=state['dof_pos'][state_rows[owner]][:,joint_ids].double()
        # Endpoint IK is certified by endpoint selection; only interiors remain.
        interior=~at_end[pending]
        result=solve_pose_grid(positions[pending],qs[pending],roots,joints,joint_limits.double(),query_mask=interior)
        precision=(result.position_error.norm(dim=-1).reshape(-1,t)<=.004)&(result.orientation_error.norm(dim=-1).reshape(-1,t)<=1e-4)
        valid_path[pending]=(precision|~interior).all(-1)
    geometric_routes=geometric_ok.reshape(n,-1).sum(-1)
    grid=valid_path.reshape(n,k*s_count)
    # Endpoints are already ordered; choose the first one with a valid route.
    first=grid.long().argmax(-1)
    valid=grid.any(-1);selected=torch.arange(n,device=rows.device)*(k*s_count)+first
    p,q,a=positions[selected],qs[selected],angles[selected]
    # Publish precisely the discrete poses and apertures checked above.
    # Padding repeats the endpoint; there is no post-selection resampling.
    lengths=route_lengths.reshape(-1)[selected]
    out_p=p[:,-1,None].expand(n,capacity,3).clone()
    out_q=q[:,-1,None].expand(n,capacity,4).clone()
    out_a=a[:,-1,None].expand(n,capacity).clone()
    out_p[:,:t]=p;out_q[:,:t]=q;out_a[:,:t]=a
    # Selection and padding copy the already checked command values unchanged.
    publish_checked=valid.clone();ix=torch.where(valid)[0]
    final_gap=route_final_gap[selected]
    final_contact_margin=start.new_zeros(n)
    if lever is not None and len(ix):
        fg,mg,fn,mn,points=lever.gaps(rows[ix],model,out_p[ix,-1],out_q[ix,-1],out_a[ix,-1],return_points=True)
        final_gap[ix]=torch.stack((fg,mg),-1)
        opposed,clamping=contact_pair_geometry(points,fn,mn)
        valid[ix] &= opposed&clamping
        final_contact_margin[ix]=contact_depth_margin(model,points,out_a[ix,-1])
    endpoint_index=ids.gather(1,(first//s_count)[:,None])[:,0]
    final_stop_gap=palm_clearance.gather(1,endpoint_index[:,None])[:,0]
    final_tip_clear=tip_clearance.gather(1,endpoint_index[:,None])[:,0]
    return JointGraspPlan(out_p,out_q,out_a,lengths,valid,dict(contact_candidates=torch.full((n,),k,device=rows.device,dtype=torch.long),endpoint_clear_candidates=endpoint_clear.sum(-1),geometry_routes=geometric_routes,refined_contact_candidates=refined_contact_count,reachable_endpoint_candidates=reachable_endpoint_count,inverse_routes=grid.sum(-1),published_route_checked=publish_checked,final_contact_gap_m=final_gap,final_contact_depth_margin_m=final_contact_margin,final_backstop_gap_m=final_stop_gap,final_tip_panel_6mm_clear=final_tip_clear))
