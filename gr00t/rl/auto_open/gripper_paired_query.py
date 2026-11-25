"""Experimental fused paired-field query; same two spatial reads per sample.

Not selected by production. Current guard-local candidate FAILED actual-asset
exterior probes at 9mm and archived target admission; do not enable it based
on codec/unit/performance tests alone. Side zero stores two channels in the same
four-byte workspace slot. After that launch, side one combines BOTH jaws for
the SAME handle point before the original reduction. The branch code reuses
the scalar lattice, so gradient resolution needs only its selected field.
"""
import warp as wp
from gr00t.rl.auto_open.joint_grasp import SolidCollection, solid_penetration
from gr00t.rl.auto_open.joint_grasp_lever import _tcp_point
from gr00t.rl.auto_open.gripper_paired_field_codec import (
    PairedField, paired_node_bound, encode_pair, decode_pair,
    combine_paired_channels, decode_branch, encode_scratch_pair, decode_scratch_pair,
    prism_bound, combine_guard_local_channels)


@wp.func
def _gradient(field: PairedField, p: wp.vec3, cavity: int):
    local = (p-field.lower)/field.step
    x = int(wp.round(local[0])); y = int(wp.round(local[1])); z = int(wp.round(local[2]))
    g = wp.vec3(0.)
    continued=bool(False)
    if cavity!=0:
        if field.inward_sign>0. and z>=field.gradients.shape[2]:
            z=field.gradients.shape[2]-1;continued=True
        elif field.inward_sign<0. and z<0:
            z=0;continued=True
    if x >= 0 and y >= 0 and z >= 0 and x < field.gradients.shape[0] and y < field.gradients.shape[1] and z < field.gradients.shape[2]:
        packed = field.gradients[x, y, z]
        for k in range(3):
            code = packed[k] & wp.uint32(65535)
            if cavity != 0:
                code = packed[k] >> wp.uint32(16)
            g[k] = -2.+float(code)*(4./65535.)
        if continued:g[2]=0.
    return g


@wp.func
def _prism_gradient(field:PairedField,p:wp.vec3):
    g=wp.vec3(0.)
    if prism_bound(field,p)-2.e-6<field.cap:
        value=p[0];g=wp.vec3(1.,0.,0.)
        if field.forward_high-p[0]<value:
            value=field.forward_high-p[0];g=wp.vec3(-1.,0.,0.)
        if field.inward_sign*(p[2]-field.inward_limit)<value:
            g=wp.vec3(0.,0.,field.inward_sign)
    return g


@wp.kernel
def surface_point_gaps_paired(points:wp.array(dtype=wp.vec3),lengths:wp.array(dtype=wp.int32),width:int,
        owners:wp.array(dtype=wp.int64),offsets:wp.array(dtype=wp.vec3),turns:wp.array(dtype=wp.vec4),
        moving:wp.array(dtype=wp.vec4),pivot:wp.vec3,fixed_mesh:wp.uint64,moving_mesh:wp.uint64,
        fixed_low:wp.vec3,fixed_high:wp.vec3,moving_low:wp.vec3,moving_high:wp.vec3,
        cap:float,values:wp.array3d(dtype=float),solids:SolidCollection,side:int,field:PairedField,
        scratch:wp.array3d(dtype=wp.uint32)):
    row,point = wp.tid(); owner = int(owners[row])
    distance = cap
    if point < lengths[owner]:
        tcp = _tcp_point(points[owner*width+point],offsets[row],turns[row])
        local = tcp; mesh = fixed_mesh; lo = fixed_low; hi = fixed_high
        if side == 1:
            q = moving[row]; rotation = wp.quat(q[1],q[2],q[3],q[0])
            local = wp.quat_rotate_inv(rotation,local-pivot)
            mesh = moving_mesh; lo = moving_low; hi = moving_high
        pair = paired_node_bound(field,local)
        # Finish field work before the physical BVH query so its intermediate
        # values do not inflate register lifetimes through mesh traversal.
        if side == 0:
            scratch[row,point,2] = encode_scratch_pair(pair)
        else:
            fixed_pair = decode_scratch_pair(scratch[row,point,2])
            # Both guarded bodies remain in the result. Each exemption can
            # affect only its own guard, never the other body's exterior.
            values[row,point,2] = combine_guard_local_channels(fixed_pair,pair)
            values[row,point,3] = field.cap
        delta = wp.max(wp.max(lo-local,local-hi),wp.vec3(0.))
        if wp.length_sq(delta) <= cap*cap:
            query = wp.mesh_query_point_no_sign(mesh,local,2.)
            if query.result:
                nearest = wp.mesh_eval_position(mesh,query.face,query.u,query.v)
                distance = wp.min(cap,wp.length(local-nearest))
                if wp.length_sq(delta) == 0.:
                    depth = solid_penetration(solids,local)
                    if depth < 0.:
                        distance = depth
    else:
        if side == 0:
            scratch[row,point,2] = encode_scratch_pair(wp.vec3(field.cap-.01,-field.cap,0.))
        else:
            values[row,point,2] = field.cap
            values[row,point,3] = field.cap
    values[row,point,side] = distance


@wp.kernel
def resolve_paired_gradient(points:wp.array(dtype=wp.vec3),width:int,owners:wp.array(dtype=wp.int64),
        offsets:wp.array(dtype=wp.vec3),turns:wp.array(dtype=wp.vec4),moving:wp.array(dtype=wp.vec4),
        pivot:wp.vec3,axis:wp.vec3,indices:wp.array2d(dtype=wp.int64),distances:wp.array2d(dtype=float),
        hand_q:wp.array(dtype=wp.vec4),fixed_field:PairedField,moving_field:PairedField,
        translation:wp.array(dtype=wp.vec3),aperture:wp.array(dtype=float)):
    row = wp.tid(); index = int(indices[row,2])
    tcp = _tcp_point(points[int(owners[row])*width+index],offsets[row],turns[row])
    branch = decode_branch(distances[row,2])
    gradient = wp.vec3(0.); angular = float(0.)
    if branch == 1 or branch == 3 or branch == 6:
        q = moving[row]; rotation = wp.quat(q[1],q[2],q[3],q[0])
        body = wp.quat_rotate_inv(rotation,tcp-pivot)
        cavity = int(0)
        if branch == 3:
            cavity = 1
        if branch == 6:
            gradient = _prism_gradient(moving_field,body)
        else:
            gradient = _gradient(moving_field,body,cavity)
        angular = wp.dot(gradient,-wp.cross(axis,body))
        gradient = wp.quat_rotate(rotation,gradient)
    else:
        cavity = int(0)
        if branch == 2:
            cavity = 1
        if branch == 5:
            gradient = _prism_gradient(fixed_field,tcp)
        else:
            gradient = _gradient(fixed_field,tcp,cavity)
    qh = hand_q[row]
    translation[row] = -wp.quat_rotate(wp.quat(qh[1],qh[2],qh[3],qh[0]),gradient)
    aperture[row] = angular
