"""Experimental fixed-budget query using complete surface-patch certificates.

Not selected by production. Original signed physical BVH calculations remain
bit-for-bit the same; the field result certifies assigned complete patches.
"""
import warp as wp
from gr00t.rl.auto_open.joint_grasp import SolidCollection,solid_penetration
from gr00t.rl.auto_open.joint_grasp_lever import _tcp_point
from gr00t.rl.auto_open.gripper_support_field import SupportField,patch_field_bound,GuardCellField,patch_cell_bound,patch_cell_data


@wp.kernel
def surface_point_gaps_support(points:wp.array(dtype=wp.vec3),lengths:wp.array(dtype=wp.int32),width:int,
        owners:wp.array(dtype=wp.int64),offsets:wp.array(dtype=wp.vec3),turns:wp.array(dtype=wp.vec4),
        moving:wp.array(dtype=wp.vec4),pivot:wp.vec3,fixed_mesh:wp.uint64,moving_mesh:wp.uint64,
        fixed_low:wp.vec3,fixed_high:wp.vec3,moving_low:wp.vec3,moving_high:wp.vec3,
        cap:float,values:wp.array3d(dtype=float),solids:SolidCollection,side:int,field:SupportField,
        metadata:wp.array(dtype=wp.uint32)):
    row,point=wp.tid();owner=int(owners[row])
    distance=cap;outer=field.cap
    if point<lengths[owner]:
        local=_tcp_point(points[owner*width+point],offsets[row],turns[row])
        mesh=fixed_mesh;lo=fixed_low;hi=fixed_high;rotation=wp.quat_identity()
        if side==1:
            q=moving[row];rotation=wp.quat(q[1],q[2],q[3],q[0])
            local=wp.quat_rotate_inv(rotation,local-pivot)
            mesh=moving_mesh;lo=moving_low;hi=moving_high
        q=turns[row]
        outer=patch_field_bound(field,local,metadata[owner*width+point],wp.quat(q[1],q[2],q[3],q[0]),rotation,side)
        # End certificate intermediate lifetimes before original BVH traversal.
        delta=wp.max(wp.max(lo-local,local-hi),wp.vec3(0.))
        if wp.length_sq(delta)<=cap*cap:
            query=wp.mesh_query_point_no_sign(mesh,local,2.)
            if query.result:
                nearest=wp.mesh_eval_position(mesh,query.face,query.u,query.v)
                distance=wp.min(cap,wp.length(local-nearest))
                if wp.length_sq(delta)==0.:
                    depth=solid_penetration(solids,local)
                    if depth<0.:distance=depth
    values[row,point,side]=distance
    values[row,point,side+2]=outer


@wp.kernel
def surface_point_gaps_cells(points:wp.array(dtype=wp.vec3),lengths:wp.array(dtype=wp.int32),width:int,
        owners:wp.array(dtype=wp.int64),offsets:wp.array(dtype=wp.vec3),turns:wp.array(dtype=wp.vec4),
        moving:wp.array(dtype=wp.vec4),pivot:wp.vec3,fixed_mesh:wp.uint64,moving_mesh:wp.uint64,
        fixed_low:wp.vec3,fixed_high:wp.vec3,moving_low:wp.vec3,moving_high:wp.vec3,
        cap:float,values:wp.array3d(dtype=float),solids:SolidCollection,side:int,field:GuardCellField,
        metadata:wp.array(dtype=wp.uint32)):
    row,point=wp.tid();owner=int(owners[row])
    distance=cap;outer=field.cap
    if point<lengths[owner]:
        local=_tcp_point(points[owner*width+point],offsets[row],turns[row])
        mesh=fixed_mesh;lo=fixed_low;hi=fixed_high;rotation=wp.quat_identity()
        if side==1:
            q=moving[row];rotation=wp.quat(q[1],q[2],q[3],q[0])
            local=wp.quat_rotate_inv(rotation,local-pivot)
            mesh=moving_mesh;lo=moving_low;hi=moving_high
        q=turns[row]
        outer=patch_cell_bound(field,local,metadata[owner*width+point],wp.quat(q[1],q[2],q[3],q[0]),rotation,side)
        # End certificate intermediate lifetimes before original BVH traversal.
        delta=wp.max(wp.max(lo-local,local-hi),wp.vec3(0.))
        if wp.length_sq(delta)<=cap*cap:
            query=wp.mesh_query_point_no_sign(mesh,local,2.)
            if query.result:
                nearest=wp.mesh_eval_position(mesh,query.face,query.u,query.v)
                distance=wp.min(cap,wp.length(local-nearest))
                if wp.length_sq(delta)==0.:
                    depth=solid_penetration(solids,local)
                    if depth<0.:distance=depth
    values[row,point,side]=distance
    values[row,point,side+2]=outer


@wp.kernel
def resolve_cell_gradient(points:wp.array(dtype=wp.vec3),width:int,owners:wp.array(dtype=wp.int64),
        offsets:wp.array(dtype=wp.vec3),turns:wp.array(dtype=wp.vec4),moving:wp.array(dtype=wp.vec4),
        pivot:wp.vec3,axis:wp.vec3,indices:wp.array2d(dtype=wp.int64),distances:wp.array2d(dtype=float),
        hand_q:wp.array(dtype=wp.vec4),fixed_field:GuardCellField,moving_field:GuardCellField,
        metadata:wp.array(dtype=wp.uint32),translation:wp.array(dtype=wp.vec3),aperture:wp.array(dtype=float)):
    row=wp.tid();side=int(0)
    if distances[row,3]<distances[row,2]:side=1
    index=int(indices[row,side+2]);owner=int(owners[row]);q=turns[row]
    turn=wp.quat(q[1],q[2],q[3],q[0]);q=moving[row]
    rotation=wp.quat(q[1],q[2],q[3],q[0])
    local=_tcp_point(points[owner*width+index],offsets[row],turns[row])
    aperture[row]=0.;gradient=wp.vec3(0.)
    if side==1:
        body=wp.quat_rotate_inv(rotation,local-pivot)
        value,gradient,extreme=patch_cell_data(moving_field,body,metadata[owner*width+index],turn,rotation,1)
        aperture[row]=wp.dot(gradient,-wp.cross(axis,body+extreme))
        gradient=wp.quat_rotate(rotation,gradient)
    else:
        value,gradient,extreme=patch_cell_data(fixed_field,local,metadata[owner*width+index],turn,rotation,0)
    q=hand_q[row]
    translation[row]=-wp.quat_rotate(wp.quat(q[1],q[2],q[3],q[0]),gradient)


from gr00t.rl.auto_open.gripper_split_guard_field import SplitGuardField,patch_split_bound,patch_split_data

@wp.kernel
def surface_point_gaps_split(points:wp.array(dtype=wp.vec3),lengths:wp.array(dtype=wp.int32),width:int,
        owners:wp.array(dtype=wp.int64),offsets:wp.array(dtype=wp.vec3),turns:wp.array(dtype=wp.vec4),
        moving:wp.array(dtype=wp.vec4),pivot:wp.vec3,fixed_mesh:wp.uint64,moving_mesh:wp.uint64,
        fixed_low:wp.vec3,fixed_high:wp.vec3,moving_low:wp.vec3,moving_high:wp.vec3,
        cap:float,values:wp.array3d(dtype=float),solids:SolidCollection,side:int,field:SplitGuardField,
        metadata:wp.array(dtype=wp.uint32)):
    row,point=wp.tid();owner=int(owners[row])
    distance=cap;outer=field.cap
    if point<lengths[owner]:
        local=_tcp_point(points[owner*width+point],offsets[row],turns[row])
        mesh=fixed_mesh;lo=fixed_low;hi=fixed_high;rotation=wp.quat_identity()
        if side==1:
            q=moving[row];rotation=wp.quat(q[1],q[2],q[3],q[0])
            local=wp.quat_rotate_inv(rotation,local-pivot)
            mesh=moving_mesh;lo=moving_low;hi=moving_high
        q=turns[row]
        outer=patch_split_bound(field,local,metadata[owner*width+point],wp.quat(q[1],q[2],q[3],q[0]),rotation,side)
        # End certificate intermediate lifetimes before original BVH traversal.
        delta=wp.max(wp.max(lo-local,local-hi),wp.vec3(0.))
        if wp.length_sq(delta)<=cap*cap:
            query=wp.mesh_query_point_no_sign(mesh,local,2.)
            if query.result:
                nearest=wp.mesh_eval_position(mesh,query.face,query.u,query.v)
                distance=wp.min(cap,wp.length(local-nearest))
                if wp.length_sq(delta)==0.:
                    depth=solid_penetration(solids,local)
                    if depth<0.:distance=depth
    values[row,point,side]=distance
    values[row,point,side+2]=outer


@wp.kernel
def resolve_split_gradient(points:wp.array(dtype=wp.vec3),width:int,owners:wp.array(dtype=wp.int64),
        offsets:wp.array(dtype=wp.vec3),turns:wp.array(dtype=wp.vec4),moving:wp.array(dtype=wp.vec4),
        pivot:wp.vec3,axis:wp.vec3,indices:wp.array2d(dtype=wp.int64),distances:wp.array2d(dtype=float),
        hand_q:wp.array(dtype=wp.vec4),fixed_field:SplitGuardField,moving_field:SplitGuardField,
        metadata:wp.array(dtype=wp.uint32),translation:wp.array(dtype=wp.vec3),aperture:wp.array(dtype=float)):
    row=wp.tid();side=int(0)
    if distances[row,3]<distances[row,2]:side=1
    index=int(indices[row,side+2]);owner=int(owners[row]);q=turns[row]
    turn=wp.quat(q[1],q[2],q[3],q[0]);q=moving[row]
    rotation=wp.quat(q[1],q[2],q[3],q[0])
    local=_tcp_point(points[owner*width+index],offsets[row],turns[row])
    aperture[row]=0.;gradient=wp.vec3(0.)
    if side==1:
        body=wp.quat_rotate_inv(rotation,local-pivot)
        value,gradient,extreme=patch_split_data(moving_field,body,metadata[owner*width+index],turn,rotation,1)
        aperture[row]=wp.dot(gradient,-wp.cross(axis,body+extreme))
        gradient=wp.quat_rotate(rotation,gradient)
    else:
        value,gradient,extreme=patch_split_data(fixed_field,local,metadata[owner*width+index],turn,rotation,0)
    q=hand_q[row]
    translation[row]=-wp.quat_rotate(wp.quat(q[1],q[2],q[3],q[0]),gradient)
