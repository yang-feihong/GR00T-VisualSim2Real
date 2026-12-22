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

from gr00t.rl.auto_open.grasp_geometry import (
    HANDLE_CONTACT_TOLERANCE_M, world_boxes,
    original_hand_scene,
)


def contact_query_pivot(model):
    """Upload the immutable CAD joint pivot to Warp once per contact model.

    Repeated Tensor.tolist calls here synchronize the current CUDA stream.
    Like mesh bounds, this pivot is static for the model's entire lifetime.
    """
    pivot = getattr(model, '_contact_query_pivot', None)
    if pivot is None:
        pivot = wp.vec3(*model.pivot.tolist())
        model._contact_query_pivot = pivot
    return pivot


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
def _mesh_sample(mesh:wp.uint64,p:wp.vec3,solids:SolidCollection):
    distance=float(2.);normal=wp.vec3(0.)
    query=wp.mesh_query_point_sign_normal(mesh,p,2.)
    if query.result:
        nearest=wp.mesh_eval_position(mesh,query.face,query.u,query.v)
        distance=wp.length(p-nearest)
        depth=solid_penetration(solids,p)
        if depth<0.:distance=depth
        a=wp.mesh_eval_position(mesh,query.face,1.,0.)
        b=wp.mesh_eval_position(mesh,query.face,0.,1.)
        c=wp.mesh_eval_position(mesh,query.face,0.,0.)
        normal=wp.normalize(wp.cross(b-a,c-a))
    return distance,normal


@wp.kernel
def _capsule_axis_gaps(centers:wp.array(dtype=wp.vec3),axes:wp.array(dtype=wp.vec3),
                       halves:wp.array(dtype=float),radii:wp.array(dtype=float),moving:wp.array(dtype=wp.vec4),
                       pivot:wp.vec3,fixed_mesh:wp.uint64,moving_mesh:wp.uint64,
                       fixed_solids:SolidCollection,moving_solids:SolidCollection,
                       gaps:wp.array2d(dtype=float),normals:wp.array2d(dtype=wp.vec3)):
    row,side=wp.tid();center=centers[row];axis=axes[row];mesh=fixed_mesh
    solids=fixed_solids
    q=moving[row];rotation=wp.quat(q[1],q[2],q[3],q[0])
    if side==1:
        center=wp.quat_rotate_inv(rotation,center-pivot);axis=wp.quat_rotate_inv(rotation,axis);mesh=moving_mesh
        solids=moving_solids
    best=float(1.e10);normal=wp.vec3(0.);index=int(0)
    for i in range(9):
        point=center+axis*(halves[row]*(float(i)*.25-1.))
        distance,n=_mesh_sample(mesh,point,solids)
        if distance<best:best=distance;normal=n;index=i
    lo=(float(wp.max(0,index-1))*.25-1.)*halves[row]
    hi=(float(wp.min(8,index+1))*.25-1.)*halves[row]
    for _iteration in range(16):
        left=(2.*lo+hi)/3.;right=(lo+2.*hi)/3.
        a,_=_mesh_sample(mesh,center+axis*left,solids)
        b,_=_mesh_sample(mesh,center+axis*right,solids)
        if a<=b:hi=right
        else:lo=left
    distance,n=_mesh_sample(mesh,center+axis*((lo+hi)*.5),solids)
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
                    if is_convex:
                        # Authored convex CAD can have unwelded/open seams or
                        # inconsistent triangle winding. Its nearest authored
                        # normal can then call a point outside the hull inside.
                        # Use a closed, outward-oriented hull for solid signs;
                        # the original CAD above still supplies surface queries.
                        faces=points[hull.simplices].copy()
                        normal=np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
                        reverse=(normal*hull.equations[:,:3]).sum(-1)<0
                        faces[reverse]=faces[reverse][:,[0,2,1]]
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
             'gr00t.rl.auto_open.grasp_distance_gradients',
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
        from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts
        self.original_mesh_spec=ConvexParts(self.fixed_parts+self.moving_parts)
        # Build once from the same complete collision parts as hard acceptance.
        # TCP may be an authored box with no triangle mesh of its own.
        # Grasp contact generation retains its existing contact-only surfaces.
        spec=self.original_mesh_spec
        complete_fixed=torch.cat([spec.parts[j][spec.faces[j,:spec.face_sizes[j]].long()]
                                  for j in range(len(self.fixed_parts))])
        self.withdrawal_fixed=MeshDistance(complete_fixed,device)
        self.original_mesh_spec.contact_part_bodies = torch.tensor(
            [0]*len(self.fixed_parts)+[1]*len(self.moving_parts), device=self.device)
        self.original_mesh_spec.contact_model = self
        self.axis=self.pivot.new_tensor([0.,1.,0.])
        _prepare_grasp_kernels(str(self.device))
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
        full_fixed=geometry.get('fixed_contact_surfaces',f)
        full_moving=geometry.get('moving_contact_surfaces',m)
        fixed_parts=[body_local('fixed',part) for part in full_fixed.convex_parts_body]
        if 'tcp' in geometry:
            fixed_parts.extend(body_local('tcp',part) for part in geometry['tcp'].convex_parts_body)
        result = cls(fixed_tri,m.triangles_body,pivot,mq,state['gripper_position'][row,0],fixed_parts,list(full_moving.convex_parts_body),p.device,full_fixed_triangles=body_local('fixed',full_fixed.triangles_body),full_moving_triangles=full_moving.triangles_body)
        # Independent world poses are already quantized by the simulator.
        # Registering multiple rigid parts can compare two relative offsets;
        # retain their source half-ULP bounds instead of treating promotion to
        # float64 as a recovery of the lost world-position precision.
        from gr00t.rl.robot_control.precision import position_quantization_radius
        indices = [cache[name+'_body_idx'] for name in ('fixed', 'moving', 'tcp')
                   if name+'_body_idx' in cache]
        ee_error = position_quantization_radius(state['ee_pos'][row])
        body_error = position_quantization_radius(state['robot_body_state_w'][row,indices,:3]).amax()
        result.frame_registration_uncertainty_m = float(2 * (ee_error + body_error))
        return result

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
        wp.launch(_capsule_axis_gaps,dim=(angles.numel(),2),inputs=[vec(centers),vec(axis),wp.from_torch(half.float().reshape(-1).contiguous()),wp.from_torch(radius.float().reshape(-1).contiguous()),wp.from_torch(moving,dtype=wp.vec4),contact_query_pivot(self),self.fixed.mesh.id,self.moving.mesh.id,self.fixed.solids,self.moving.solids,wp.from_torch(gaps.reshape(-1,2)),wp.from_torch(normals.reshape(-1,2,3),dtype=wp.vec3)],device=str(angles.device))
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
    joint_witness: torch.Tensor | None = None


def _trajectory_geometry_chunk(model,scene,rows,positions,orientations,angles,center,axis,half,radius,margin=.003,lever=None):
    """Predict environmental clearance and unintended lever penetration."""
    n,t=angles.shape
    scene=original_hand_scene(model,scene)
    boxes=world_boxes(model,positions,orientations,angles)
    clear=scene.clear(rows[:,None].expand(n,t).reshape(-1),boxes.reshape(n*t,-1,8,3),positions.new_tensor(margin)).all(-1).reshape(n,t)
    if lever is None:raise ValueError('Joint grasp paths require selected-handle geometry')
    # The existing selected-handle surface query already enforces the contact
    # rule. Query it directly for every requested pose instead of preceding it
    # with42serial capsule-axis mesh queries per jaw and pose. All door/frame
    # scene checks and signed-gap tolerance stay shared.
    fg,mg,fn,mn=lever.gaps(rows[:,None].expand(n,t).reshape(-1),model,
        positions.reshape(-1,3),orientations.reshape(-1,4),angles.reshape(-1),
        maximum_distance=.003)
    fg,mg=fg.reshape(n,t),mg.reshape(n,t)
    fn,mn=fn.reshape(n,t,3),mn.reshape(n,t,3)

    contact_ok=(fg>=-HANDLE_CONTACT_TOLERANCE_M)&(mg>=-HANDLE_CONTACT_TOLERANCE_M)
    # Approach samples may pass near axial faces. Clamping-surface requirements
    # belong to endpoint qualification; paths retain signed penetration limits.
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


def grasp_route_geometry(model,scene,rows,p,q,a,center,axis,half,radius,lengths,dt,*,lever,query_mask,screen_only=False):
    """Shared geometry gate, preserving the common real-start contact rule."""
    requested=query_mask.clone()
    if requested.any():
        # A sparse screen without reference zero cannot identify inherited
        # handle contact. Always query that boundary, without rejecting it.
        requested[:,0]=True
    clear,checks=trajectory_geometry(model,scene,rows,p,q,a,center,axis,half,radius,
                                    lever=lever,query_mask=requested)
    if not query_mask.any():return clear,checks
    own=torch.arange(len(rows),device=rows.device)
    end=(lengths-1).clamp_max(p.shape[1]-1)
    admitted=~query_mask[own,end]
    tolerance=torch.full((*a.shape,2),HANDLE_CONTACT_TOLERANCE_M,device=a.device,dtype=a.dtype)
    if lever is not None and admitted.any():
        from gr00t.rl.auto_open.grasp_geometry import grasp_contact_tolerance
        tolerance=grasp_contact_tolerance(model,lever,rows,p,q,a,lengths)
        tolerance=torch.where(admitted[:,None,None],tolerance,torch.full_like(tolerance,HANDLE_CONTACT_TOLERANCE_M))
    from gr00t.rl.robot_control.path_acceptance import contact_departure_mask
    # Keep the existing per-handle endpoint allowance, and apply the same
    # departure history used by scene pairs to the initial jaw/handle contact.
    # A separated pair cannot regain its initial-contact grace.
    contact=torch.ones_like(query_mask)
    for side,key in enumerate(('fixed_gap','moving_gap')):
        gap=checks[key]
        # Keep metric clearance so a tolerance-band crossing is not mistaken
        # for confirmed separation of the physical jaw/handle region.
        signed=gap+tolerance[...,side]+1e-9
        signed=torch.where(torch.isfinite(gap),signed,torch.nan)
        contact &= contact_departure_mask(signed,requested,dt)
    clear=torch.where(query_mask,checks.get('scene_clear',clear)&contact,torch.ones_like(clear))
    if not hasattr(scene,'clear_pairs'):
        return clear,checks
    scene=original_hand_scene(model,scene)
    # Reuse this exact pass's scene result, never its combined handle result.
    # An omitted first sample has only a placeholder and must still be queried.
    if 'scene_clear' in checks:
        initial=checks['scene_clear'][:,0].clone()
        missing=torch.where(~query_mask[:,0])[0]
    else:  # No requested samples means trajectory_geometry returned no records.
        initial=torch.ones(len(rows),device=rows.device,dtype=torch.bool)
        missing=torch.arange(len(rows),device=rows.device)
    if len(missing):
        initial[missing]=scene.clear(rows[missing],world_boxes(model,p[missing,0],
            q[missing,0],a[missing,0]),p.new_tensor(.003)).all(-1)
    read_start = getattr(scene, "contact_start_corners", None)
    source = None if read_start is None else read_start(rows)
    if source is not None:
        from gr00t.rl.robot_control.contact_regions import contact_seed_margin
        initial &= scene.clear(rows, source, contact_seed_margin(p.new_tensor(.003))).all(-1)
    terminal_boxes=None
    terminal=initial.new_ones(len(rows))
    if admitted.any():
        terminal_boxes=world_boxes(model,p[own,end],q[own,end],a[own,end])
        terminal=scene.clear(rows,terminal_boxes,p.new_tensor(.003)).all(-1)
    inherited=torch.where(~initial | (admitted & ~terminal))[0]
    if not len(inherited):return clear,checks
    from gr00t.rl.robot_control.path_acceptance import SceneContactDeparture
    for ix in inherited.split(16):
        time=torch.arange(p.shape[1],device=p.device)[None]
        active=time<lengths[ix,None]
        # Boundary contacts are read as references for departure/arrival;
        # only the caller-selected interior samples can reject this route.
        own,time=torch.where(active)
        initial_boxes=world_boxes(model,p[ix,0],q[ix,0],a[ix,0])
        history=SceneContactDeparture(scene,rows[ix],initial_boxes,p.new_tensor(.003),p.shape[1],
            terminal_corners=None if terminal_boxes is None else terminal_boxes[ix],allow_arrival=admitted[ix])
        if screen_only:
            # Only definite boundary-window/new-pair failures can reject this
            # sparse screen. Full history remains mandatory before admission.
            own,time=torch.where(query_mask[ix])
        chunk=max(1,4194304//max(1,history.initial_pairs.shape[-1]))
        for begin in range(0,len(own),chunk):
            oo,tt=own[begin:begin+chunk],time[begin:begin+chunk]
            boxes=world_boxes(model,p[ix[oo],tt],q[ix[oo],tt],a[ix[oo],tt])
            if screen_only:
                okay=history.screen(oo,boxes,p.new_tensor(.003),tt*dt,
                    remaining_s=(lengths[ix[oo]]-1-tt)*dt)
                clear[ix[oo],tt]=okay&contact[ix[oo],tt]
            else:
                history.observe(oo,tt,boxes,p.new_tensor(.003),dt)
        if not screen_only:
            okay=history.sample_acceptance(lengths[ix],dt)
            clear[ix]=torch.where(query_mask[ix],okay&contact[ix],clear[ix])
    return clear,checks


@planning_precision
def plan_joint_grasp(state,rows,model,scene,center,axis,radius,half,q_open,q_closed,
                     end_orientation,joint_ids,joint_limits,capacity=1024,free_axis=None,lever=None,state_rows=None,control_dt=.02,*,door_normal,panel_body_index,endpoint_filter=None):
    """Plan fixed EE/aperture references and check their IK reachability.

    Select one admitted grasp endpoint and sample bounded FK connections.
    Unresolved rows retain the Cartesian initializer fallback. All proposals
    preserve synchronized opening/closure and the original full certificates.
    """
    if control_dt<=0:
        raise ValueError('Joint grasp control timestep must be positive')
    # Scene owners can repeat while hypothetical starts occupy separate rows.
    state_rows=rows if state_rows is None else state_rows
    if state_rows.shape!=rows.shape:
        raise ValueError('State and scene owner indices must have matching shapes')
    # Continue the published target trajectory; measured state supplies IK seeds.
    from gr00t.rl.robot_control.ee_commands import previous_ee_target
    start,start_q=previous_ee_target(state,state_rows)
    start,start_q=start.double(),start_q.double()
    q0=state['gripper_command'][state_rows,0].double()
    from gr00t.rl.auto_open.joint_grasp_endpoint import solve_grasp_endpoints
    free=axis if free_axis is None else free_axis
    # Select the grasp against task geometry, excluding room obstacles.
    # The arrival path checks the full scene without readmitting the endpoint.
    from copy import copy
    endpoint_scene=copy(scene);endpoint_scene.room=None
    chosen,chosen_q,chosen_angle,eligible,tip_clearance,palm_clearance=solve_grasp_endpoints(
        model,endpoint_scene,lever,rows,center,end_orientation.double(),free,half,radius,
        q_open,q_closed,door_normal,panel_body_index)
    n,k=eligible.shape
    endpoint_clear=eligible.clone()
    refined_contact_count=eligible.sum(-1)
    ix=torch.where(eligible.reshape(-1))[0]
    endpoint_reachable=torch.zeros_like(eligible)
    endpoint_joints=chosen.new_zeros((n,k,6))
    if len(ix):
        own=torch.arange(n,device=rows.device)[:,None].expand(n,k).reshape(-1)[ix]
        roots=state['root_states'][state_rows[own]].double()
        joints=state['dof_pos'][state_rows[own]][:,joint_ids].double()
        from gr00t.rl.auto_open.grasp_kinematics import endpoint_inverse
        reachable,seeds=endpoint_inverse(chosen.reshape(-1,3)[ix],chosen_q.reshape(-1,4)[ix],
                                        roots,joints,joint_limits.double())
        endpoint_joints.reshape(-1,6)[ix]=seeds
        endpoint_reachable.reshape(-1)[ix]=reachable
    eligible &= endpoint_reachable
    reachable_endpoint_count=eligible.sum(-1)
    if endpoint_filter is not None:
        eligible &= endpoint_filter(chosen,chosen_q,eligible,endpoint_joints)
    followup_endpoint_count=eligible.sum(-1)
    normal_position=(chosen*door_normal.double()[:,None]).sum(-1)
    travel=(chosen-start[:,None]).norm(dim=-1)
    ids=rank_grasp_endpoints(normal_position,travel,eligible)
    chosen=chosen.gather(1,ids[...,None].expand(n,k,3))
    chosen_q=chosen_q.gather(1,ids[...,None].expand(n,k,4))
    chosen_angle=chosen_angle.gather(1,ids)
    eligible=eligible.gather(1,ids)
    endpoint_joints=endpoint_joints.gather(1,ids[...,None].expand(n,k,6))
    from gr00t.rl.auto_open.ee_initial_route import (initial_grasp_route_bank,
        GRASP_ROUTE_CANDIDATE_COUNT)
    from gr00t.rl.auto_open.ee_gradient_route import QUERIES
    from gr00t.rl.robot_control.pose_planning import validate_pose_path
    out_p=published_tensor(start[:,None].expand(n,capacity,3).clone())
    out_q=published_tensor(start_q[:,None].expand(n,capacity,4).clone())
    out_a=published_tensor(q0[:,None].expand(n,capacity).clone())
    witness=start.new_full((n,capacity,6),torch.nan)
    lengths=torch.ones(n,device=rows.device,dtype=torch.long)
    valid=torch.zeros(n,device=rows.device,dtype=torch.bool)
    attempted=torch.zeros(n,device=rows.device,dtype=torch.long)
    geometric_routes=torch.zeros_like(attempted);inverse_routes=torch.zeros_like(attempted)
    geometry_queries=torch.zeros_like(attempted);inverse_queries=torch.zeros_like(attempted)
    inverse_probe_queries=torch.zeros_like(attempted)
    inverse_probe_rejections=torch.zeros_like(attempted)
    optimization_queries=torch.zeros_like(attempted)
    selected_route=torch.full_like(attempted,-1)
    # Sample kinematically valid connections first. Cartesian optimization is
    # a bounded fallback, not repeated work before an already usable connection.
    connection_attempts=torch.zeros_like(attempted)
    connection_selected=torch.full_like(attempted,-1)
    pending=torch.where(~valid & eligible[:,0])[0] if lever is not None else rows[:0]
    if len(pending):
        from .grasp_connection_search import search_configuration_connections
        roots=state['root_states'][state_rows[pending]].double()
        joints=state['dof_pos'][state_rows[pending]][:,joint_ids].double()
        cp,cq,ca,cl,okay,cd=search_configuration_connections(
            start[pending],start_q[pending],chosen[pending,0],chosen_q[pending,0],
            roots,joints,endpoint_joints[pending,0],q0[pending],q_open[pending],
            chosen_angle[pending,0],joint_limits.double(),dt=control_dt,capacity=capacity,
            model=model,lever=lever,scene=scene,rows=rows[pending],center=center[pending],
            axis=axis[pending],half=half[pending],radius=radius[pending],panel_index=panel_body_index)
        connection_attempts[pending]=cd['attempts']
        attempted[pending]+=cd['attempts']
        inverse_queries[pending]+=cd['inverse_queries'];geometry_queries[pending]+=cd['geometry_queries']
        inverse_routes[pending]+=cd['inverse_routes'];geometric_routes[pending]+=cd['geometry_routes']
        good=pending[okay]
        out_p[good],out_q[good],out_a[good]=cp[okay],cq[okay],ca[okay]
        lengths[good]=cl[okay];valid[good]=True
        if "joint_witness" in cd:witness[good]=cd["joint_witness"][okay]
        selected_route[good]=GRASP_ROUTE_CANDIDATE_COUNT+1+cd['selected'][okay]
        connection_selected[pending]=cd['selected']
    # The ranked target is fixed before trajectory optimization. All initial
    # routes are initializer candidates; only the selected curve is optimized.
    for endpoint in (0,):
        own=torch.where(eligible[:,endpoint] & ~valid)[0]
        if not len(own):continue
        bank=initial_grasp_route_bank(start[own],start_q[own],chosen[own,endpoint],
            chosen_q[own,endpoint],q0[own],q_open[own],chosen_angle[own,endpoint],
            dt=control_dt,capacity=capacity,candidate_count=GRASP_ROUTE_CANDIDATE_COUNT)
        route=torch.arange(GRASP_ROUTE_CANDIDATE_COUNT,device=rows.device).repeat(len(own))
        own=own.repeat_interleave(GRASP_ROUTE_CANDIDATE_COUNT)
        p,q,a,length=(value.flatten(0,1) for value in bank)
        # Candidate geometry supplies an initializer only. Optimize exactly
        # one selected curve per owner below, never this entire route bank.
        attempted.index_add_(0,own,torch.ones_like(own))
        fits=length<=capacity
        local=torch.where(fits)[0]
        if not len(local):continue
        own,route=own[local],route[local];p,q,a,length=p[local],q[local],a[local],length[local]
        active=torch.arange(capacity,device=rows.device)[None]<(length-1)[:,None]
        probe=torch.zeros_like(active)
        indices=((length-1)[:,None]*start.new_tensor([0.,.125,.25,.5,.75,.875,1.])[None]).long()
        probe.scatter_(1,indices,True)
        probe &= active
        # An original-sample IK failure already makes this route impossible.
        # Preserve the full path and initial residual-fade reference; survivors
        # still receive the original dense mesh and complete interior IK checks.
        inverse_probe = probe & (torch.arange(capacity,device=rows.device)[None] < (length-1)[:,None])
        inverse_probe_queries.index_add_(0,own,inverse_probe.sum(-1))
        inverse_queries.index_add_(0,own,inverse_probe.sum(-1))
        roots=state['root_states'][state_rows[own]].double()
        joints=state['dof_pos'][state_rows[own]][:,joint_ids].double()
        preliminary,_=validate_pose_path(p,q,length,roots,joints,joint_limits.double(),
            start_residual_fade_m=.05,terminal_residual_fade_m=.05,deduplicate_requests=True,checked_mask=inverse_probe)
        inverse_probe_rejections.index_add_(0,own,(~preliminary).long())
        if not preliminary.any():continue
        own,route=own[preliminary],route[preliminary];p,q,a,length,active,probe=(p[preliminary],q[preliminary],a[preliminary],
            length[preliminary],active[preliminary],probe[preliminary])
        geometry_queries.index_add_(0,own,probe.sum(-1))
        clear,_=grasp_route_geometry(model,scene,rows[own],p,q,a,center[own],axis[own],half[own],radius[own],length,control_dt,lever=lever,query_mask=probe)
        keep=clear.all(-1)
        if not keep.any():continue
        own,route=own[keep],route[keep];p,q,a,length,active,probe=p[keep],q[keep],a[keep],length[keep],active[keep],probe[keep]
        geometry_queries.index_add_(0,own,(active & ~probe).sum(-1))
        clear,_=grasp_route_geometry(model,scene,rows[own],p,q,a,center[own],axis[own],half[own],radius[own],length,control_dt,lever=lever,query_mask=active)
        keep=clear.all(-1)
        geometric_routes.index_add_(0,own,keep.long())
        if not keep.any():continue
        own,route=own[keep],route[keep];p,q,a,length=p[keep],q[keep],a[keep],length[keep]
        roots=state['root_states'][state_rows[own]].double()
        joints=state['dof_pos'][state_rows[own]][:,joint_ids].double()
        interior=torch.arange(capacity,device=rows.device)[None]<(length-1)[:,None]
        inverse_queries.index_add_(0,own,interior.sum(-1))
        reachable,_=validate_pose_path(p,q,length,roots,joints,joint_limits.double(),
            start_residual_fade_m=.05,terminal_residual_fade_m=.05,deduplicate_requests=True,checked_mask=interior)
        inverse_routes.index_add_(0,own,reachable.long())
        # Keep candidate identity while the scene owners repeat. Select only
        # after every candidate has passed the same complete path gates.
        # Rank the actually published curves with the same soft objective as
        # the connection bank. Hard-certified positive red costs remain valid.
        from .gripper_soft_region import GripperSoftRegion,select_red_routes
        scores=p.new_full((len(p),),torch.inf)
        certified=torch.where(reachable)[0]
        if len(certified):
            soft=GripperSoftRegion(model,getattr(lever,'outer_scene',scene),rows[own[certified]],panel_body_index,lever=lever)
            width=int(length[certified].max())
            from .gripper_soft_objective import published_soft_cost
            scores[certified]=published_soft_cost(soft,model,lever,p[certified,:width],q[certified,:width],a[certified,:width],length[certified],control_dt).to(scores)
        best=select_red_routes(own,scores,length,n)
        take=reachable & (torch.arange(len(p),device=rows.device)==best[own])
        good=own[take]
        out_p[good],out_q[good],out_a[good]=p[take],q[take],a[take]
        lengths[good]=length[take];valid[good]=True
        selected_route[good]=route[take]
        if valid.all():break
    # A Cartesian chord may cross a constrained inverse branch even when its
    # endpoint is reachable. Reuse an FK-guided proposal only for unresolved
    # owners; certify its continuous command samples with the same gates.
    branch_attempts=torch.zeros_like(attempted)
    own=torch.where(~valid & eligible[:,0]
        & ((inverse_probe_rejections>0) | (geometric_routes>0)))[0]
    if len(own):
        from gr00t.rl.auto_open.ee_initial_route import configuration_grasp_route
        roots=state['root_states'][state_rows[own]].double()
        joints=state['dof_pos'][state_rows[own]][:,joint_ids].double()
        # Continue the previous EE target, using measured joints only as
        # an inverse seed. Never introduce an FK(measured) waypoint.
        from gr00t.rl.robot_control.pose_planning import solve_pose_targets
        inverse_start=solve_pose_targets(start[own],start_q[own],
            base_position_world=roots[:,:3],base_orientation_world_xyzw=roots[:,[4,5,6,3]],
            initial_arm_joint_positions=joints,joint_limits=joint_limits.double(),
            position_tolerance_m=1e-7,orientation_tolerance=1e-7,iterations_per_waypoint=120)
        joints=inverse_start.arm_joint_positions
        p,q,a,length,seeds=configuration_grasp_route(start[own],start_q[own],
            chosen[own,0],chosen_q[own,0],roots,joints,endpoint_joints[own,0],
            q0[own],q_open[own],chosen_angle[own,0],dt=control_dt,capacity=capacity,
            aperture_context=(model,lever,rows[own]) if lever is not None else None)
        branch_attempts[own]=1
        attempted[own]+=1
        fits=length<=capacity
        if fits.any():
            own,roots,joints,p,q,a,length,seeds=(v[fits] for v in
                (own,roots,joints,p,q,a,length,seeds))
            active=torch.arange(capacity,device=rows.device)[None]<(length-1)[:,None]
            inverse_queries.index_add_(0,own,active.sum(-1))
            reachable,_=validate_pose_path(p,q,length,roots,joints,joint_limits.double(),
                start_residual_fade_m=.05,terminal_residual_fade_m=.05,
                checked_mask=active,sample_seeds=seeds,max_joint_step_rad=3.*control_dt)
            inverse_routes.index_add_(0,own,reachable.long())
            if reachable.any():
                own,p,q,a,length,active=(v[reachable] for v in (own,p,q,a,length,active))
                geometry_queries.index_add_(0,own,active.sum(-1))
                clear,_=grasp_route_geometry(model,scene,rows[own],p,q,a,center[own],
                    axis[own],half[own],radius[own],length,control_dt,lever=lever,query_mask=active)
                okay=clear.all(-1)
                geometric_routes.index_add_(0,own,okay.long())
                good=own[okay]
                out_p[good],out_q[good],out_a[good]=p[okay],q[okay],a[okay]
                lengths[good]=length[okay];valid[good]=True
                selected_route[good]=GRASP_ROUTE_CANDIDATE_COUNT
    # Hard feasibility is the start of soft refinement, not its stopping
    # criterion. Optimize only one already admitted path per scene owner;
    # Geometric initializer selection consumes no trajectory optimization.
    refinement_before=start.new_zeros(n);refinement_after=start.new_zeros(n)
    refinement_used=torch.zeros_like(valid)
    aperture_refinement_evaluations=torch.zeros_like(lengths)
    own=torch.where(valid & (optimization_queries==0))[0] if lever is not None else rows[:0]
    if len(own):
        from .grasp_red_refinement import refine_grasp
        values=refine_grasp(out_p[own],out_q[own],out_a[own],lengths[own],witness[own],
            rows[own],state['root_states'][state_rows[own]].double(),
            state['dof_pos'][state_rows[own]][:,joint_ids].double(),joint_limits.double(),q_open[own],
            model=getattr(model,'refinement_model',model),scene=scene,lever=lever,center=center[own],axis=axis[own],
            half=half[own],radius=radius[own],panel_index=panel_body_index,dt=control_dt)
        out_p[own],out_q[own],out_a[own],lengths[own],witness[own]=values[:5]
        diagnostic=values[5]
        valid[own] &= diagnostic['valid']
        optimization_queries[own]+=diagnostic['evaluations']*QUERIES
        aperture_refinement_evaluations[own]=diagnostic['aperture_evaluations']
        refinement_before[own]=diagnostic['before'].to(refinement_before);refinement_after[own]=diagnostic['after'].to(refinement_after)
        refinement_used[own]=diagnostic['used']
    endpoint_index=ids[:,0]
    final_stop_gap=palm_clearance.gather(1,endpoint_index[:,None])[:,0]
    final_tip_clear=tip_clearance.gather(1,endpoint_index[:,None])[:,0]
    from gr00t.rl.auto_open.grasp_capture import closure_is_monotone
    monotone=closure_is_monotone(out_a,lengths)
    valid &= monotone
    return JointGraspPlan(out_p,out_q,out_a,lengths,valid,dict(
        contact_candidates=torch.full((n,),k,device=rows.device,dtype=torch.long),
        endpoint_clear_candidates=endpoint_clear.sum(-1),geometry_routes=geometric_routes,
        refined_contact_candidates=refined_contact_count,reachable_endpoint_candidates=reachable_endpoint_count,
        followup_endpoint_candidates=followup_endpoint_count,
        inverse_routes=inverse_routes,published_route_checked=valid.clone(),
        branch_route_attempts=branch_attempts,
        connection_route_attempts=connection_attempts,connection_selected=connection_selected,
        attempted_routes=attempted,selected_route=selected_route,
        route_geometry_queries=geometry_queries,route_inverse_queries=inverse_queries,
        optimization_evaluations=optimization_queries//QUERIES,
        aperture_refinement_evaluations=aperture_refinement_evaluations,
        red_refinement_before=refinement_before,red_refinement_after=refinement_after,
        red_refinement_used=refinement_used,
        route_inverse_probe_queries=inverse_probe_queries,route_inverse_probe_rejections=inverse_probe_rejections,
        selected_target_position_world_m=chosen[:,0],selected_target_orientation_world_wxyz=chosen_q[:,0],
        selected_target_aperture_rad=chosen_angle[:,0],
        closure_monotone=monotone,
        final_backstop_gap_m=final_stop_gap,final_tip_panel_6mm_clear=final_tip_clear),joint_witness=witness)
