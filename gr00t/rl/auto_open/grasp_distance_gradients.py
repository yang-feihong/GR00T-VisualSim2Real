"""Closest-feature derivatives for optimization; physical contact normals stay separate."""
import warp as wp
from .joint_grasp import SolidCollection
from .joint_grasp_lever import _tcp_point
wp.set_module_options({'enable_backward':False,'fast_math':False})


@wp.func
def distance_gradient(mesh:wp.uint64,solids:SolidCollection,p:wp.vec3,signed:float):
    normal=wp.vec3(0.)
    if signed<0.:
        # Match the SAME deepest connected solid used by solid_penetration.
        depth=float(0.)
        for i in range(solids.meshes.shape[0]):
            lo=solids.lower[i];hi=solids.upper[i]
            if p[0]>=lo[0] and p[0]<=hi[0] and p[1]>=lo[1] and p[1]<=hi[1] and p[2]>=lo[2] and p[2]<=hi[2]:
                query=wp.mesh_query_point_sign_normal(solids.meshes[i],p,2.)
                if solids.convex[i]==0:query=wp.mesh_query_point_sign_winding_number(solids.meshes[i],p,2.)
                if query.result and query.sign<0.:
                    nearest=wp.mesh_eval_position(solids.meshes[i],query.face,query.u,query.v)
                    length=wp.length(p-nearest)
                    if -length<depth:
                        depth=-length;normal=(nearest-p)/wp.max(length,1.e-12)
    else:
        query=wp.mesh_query_point_sign_normal(mesh,p,2.)
        if query.result:
            nearest=wp.mesh_eval_position(mesh,query.face,query.u,query.v)
            length=wp.length(p-nearest)
            if length>1.e-8:
                # At an edge/corner the unsigned distance derivative is NOT
                # generally the normal of the triangle chosen by the BVH.
                normal=(p-nearest)/length
            else:
                a=wp.mesh_eval_position(mesh,query.face,1.,0.)
                b=wp.mesh_eval_position(mesh,query.face,0.,1.)
                c=wp.mesh_eval_position(mesh,query.face,0.,0.)
                normal=wp.normalize(wp.cross(b-a,c-a))
    return normal


@wp.kernel
def resolve_distance_contacts(points:wp.array(dtype=wp.vec3),width:int,owners:wp.array(dtype=wp.int64),
        offsets:wp.array(dtype=wp.vec3),turns:wp.array(dtype=wp.vec4),moving:wp.array(dtype=wp.vec4),
        pivot:wp.vec3,fixed_mesh:wp.uint64,moving_mesh:wp.uint64,
        fixed_solids:SolidCollection,moving_solids:SolidCollection,
        indices:wp.array2d(dtype=wp.int64),distances:wp.array2d(dtype=float),cap:float,
        normals:wp.array2d(dtype=wp.vec3),contacts:wp.array2d(dtype=wp.vec3)):
    row,side=wp.tid();index=int(indices[row,side])
    local=_tcp_point(points[int(owners[row])*width+index],offsets[row],turns[row])
    contacts[row,side]=local;normals[row,side]=wp.vec3(0.)
    if distances[row,side]>=cap:return
    mesh=fixed_mesh;position=local;solids=fixed_solids
    q=moving[row];rotation=wp.quat(q[1],q[2],q[3],q[0])
    if side==1:
        mesh=moving_mesh;position=wp.quat_rotate_inv(rotation,local-pivot);solids=moving_solids
    normal=distance_gradient(mesh,solids,position,distances[row,side])
    if side==1:normal=wp.quat_rotate(rotation,normal)
    normals[row,side]=normal
