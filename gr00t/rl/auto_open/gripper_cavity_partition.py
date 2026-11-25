"""Offline cavity labels on the assembled gripper skin, including its back.

Membership in the open air between the actual jaws labels the inner floor and
ceiling, including microscopic steps. Multi-view rays label the connected back
wall. A distant-view occlusion alone never defines an exterior surface.
"""
import numpy as np
import warp as wp
from gr00t.rl.pick.root_clearance import _triangle_point


@wp.kernel
def _complete_micro_faces(mesh:wp.uint64,points:wp.array(dtype=wp.vec3),
                          original:wp.array(dtype=wp.int32),result:wp.array(dtype=wp.int32)):
    i=wp.tid();result[i]=original[i]
    if original[i]!=0:return
    a=points[3*i];b=points[3*i+1];c=points[3*i+2]
    for sample in range(7):
        point=(a+b+c)/3.
        if sample==1:point=a
        if sample==2:point=b
        if sample==3:point=c
        if sample==4:point=(a+b)*.5
        if sample==5:point=(b+c)*.5
        if sample==6:point=(c+a)*.5
        hit=wp.mesh_query_point_no_sign(mesh,point,1.e-5)
        if hit.result:
            d=wp.mesh_eval_position(mesh,hit.face,1.,0.)
            e=wp.mesh_eval_position(mesh,hit.face,0.,1.)
            f=wp.mesh_eval_position(mesh,hit.face,0.,0.)
            # A single convex inner triangle must cover ALL three vertices
            # within10um. Convex combinations then prove this for the entire
            # candidate face, not only the seven lookup samples. Sources are
            # frozen original labels, so the completion cannot grow outward.
            if wp.length_sq(a-_triangle_point(a,d,e,f))<=1.e-10 and wp.length_sq(b-_triangle_point(b,d,e,f))<=1.e-10 and wp.length_sq(c-_triangle_point(c,d,e,f))<=1.e-10:
                result[i]=1
                break


def complete_inner_micro_faces(triangles,labels,device='cpu'):
    """Absorb whole, certified10um CAD seam slivers into the adjacent inner wall."""
    inner=triangles[labels]
    if not len(inner):return labels
    ip=wp.array(inner.astype(np.float32).reshape(-1,3),dtype=wp.vec3,device=device)
    ix=wp.array(np.arange(inner.size//3,dtype=np.int32),dtype=wp.int32,device=device)
    mesh=wp.Mesh(ip,ix)
    points=wp.array(triangles.astype(np.float32).reshape(-1,3),dtype=wp.vec3,device=device)
    original=wp.array(labels.astype(np.int32),dtype=wp.int32,device=device)
    result=wp.empty(len(labels),dtype=wp.int32,device=device)
    wp.launch(_complete_micro_faces,dim=len(labels),inputs=[mesh.id,points,original,result],device=device)
    return result.numpy().astype(bool)


@wp.kernel
def _visible(mesh: wp.uint64, fixed_mesh: wp.uint64, moving_mesh: wp.uint64,
             points: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3),
             first_x: float, last_x: float, lateral_low: float, lateral_high: float,
             floor_max_z: float, side: int, bits: wp.array2d(dtype=wp.int32)):
    face, sample = wp.tid()
    a = points[3*face]; b = points[3*face+1]; c = points[3*face+2]
    center = (a+b+c)/3.
    point = center
    if sample == 1: point = .98*a+.02*center
    if sample == 2: point = .98*b+.02*center
    if sample == 3: point = .98*c+.02*center
    if sample == 4: point = .49*(a+b)+.02*center
    if sample == 5: point = .49*(b+c)+.02*center
    if sample == 6: point = .49*(c+a)+.02*center
    bits[face, sample] = 0
    if point[1] <= lateral_low or point[1] >= lateral_high:
        return
    # Direct membership in the air between the actual two jaw surfaces.
    # This includes microscopic cavity steps hidden from a distant source.
    probe = point+normals[face]*1.e-5
    bottom = wp.mesh_query_ray(fixed_mesh, wp.vec3(probe[0], probe[1], .3), wp.vec3(0., 0., -1.), .6)
    top = wp.mesh_query_ray(moving_mesh, wp.vec3(probe[0], probe[1], -.3), wp.vec3(0., 0., 1.), .6)
    if bottom.result and top.result:
        low = .3-bottom.t
        high = -.3+top.t
        if high > low+1.e-5 and probe[2] >= low-1.e-6 and probe[2] <= high+1.e-6:
            bits[face, sample] = 1
            return
    # Each jaw's own inner wall extends beyond the other jaw's footprint in
    # the open reference pose. Requiring an opposing ray at every XY point
    # would wrongly classify those genuine pad edges as exterior surfaces.
    # The authored fixed-pad height distinguishes its floor from wrist tops.
    if floor_max_z > -1.e5 and point[0] >= first_x:
        if side == 0 and point[0] <= last_x+.001 and point[2] <= floor_max_z+1.e-6 and normals[face][2] > 1.e-5:
            if bottom.result and probe[2] >= .3-bottom.t-1.e-6:
                bits[face, sample] = 1
                return
        if side == 1 and point[0] <= last_x+.025 and normals[face][2] < -1.e-5:
            if top.result and probe[2] <= -.3+top.t+1.e-6:
                bits[face, sample] = 1
                return
    for view in range(32):
        x = first_x+(last_x-first_x)*float(view)/24.
        if view == 25: x = point[0]
        if view == 26: x = point[0]-.0001
        if view == 27: x = point[0]+.0001
        if view == 28: x = point[0]-.0005
        if view == 29: x = point[0]+.0005
        if view == 30: x = point[0]-.001
        if view == 31: x = point[0]+.001
        bottom = wp.mesh_query_ray(fixed_mesh, wp.vec3(x, point[1], .3), wp.vec3(0., 0., -1.), .6)
        top = wp.mesh_query_ray(moving_mesh, wp.vec3(x, point[1], -.3), wp.vec3(0., 0., 1.), .6)
        if bottom.result and top.result:
            low = .3-bottom.t
            high = -.3+top.t
            if high > low+1.e-5:
                origin = wp.vec3(x, point[1], (low+high)*.5)
                delta = point-origin
                distance = wp.length(delta)
                if distance > 1.e-7 and wp.dot(normals[face], origin-point) > 1.e-9:
                    hit = wp.mesh_query_ray(mesh, origin, delta/distance, distance+2.e-6)
                    if hit.result and wp.abs(hit.t-distance) <= 2.e-6:
                        bits[face, sample] = 1
                        break


def partition_cavity(fixed, moving, x_bounds, lateral_bounds, *, resolution=.0005, device='cpu', fixed_floor_max_z=None):
    """Split mixed patches offline; never exempt an entire partly visible face.

    Inputs and outputs are in the same reference open frame. Exact physical
    skin planes are preserved; subdivision changes neither solids nor distance.
    Normals are calculated in float64 so microscopic CAD risers retain their
    direction even when their float32 vertices nearly coincide.
    """
    fixed = np.asarray(fixed, dtype=np.float64)
    moving = np.asarray(moving, dtype=np.float64)
    keepalive = []
    for triangles in (np.concatenate((fixed, moving)), fixed, moving):
        p = wp.array(triangles.astype(np.float32).reshape(-1, 3), dtype=wp.vec3, device=device)
        i = wp.array(np.arange(len(triangles)*3, dtype=np.int32), dtype=wp.int32, device=device)
        keepalive.append((p, i, wp.Mesh(p, i)))
    result = []
    for side,triangles in enumerate((fixed, moving)):
        pending = triangles
        final_triangles = []; final_labels = []
        for _ in range(24):
            if not len(pending): break
            normal = np.cross(pending[:, 1]-pending[:, 0], pending[:, 2]-pending[:, 0])
            normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1.e-30)
            points = wp.array(pending.astype(np.float32).reshape(-1, 3), dtype=wp.vec3, device=device)
            normals = wp.array(normal.astype(np.float32), dtype=wp.vec3, device=device)
            bits = wp.zeros((len(pending), 7), dtype=wp.int32, device=device)
            wp.launch(_visible, dim=(len(pending), 7), inputs=[*(a[2].id for a in keepalive),
                points, normals, *x_bounds, *lateral_bounds,
                -1.e10 if fixed_floor_max_z is None else fixed_floor_max_z, side, bits], device=device)
            visible = bits.numpy().astype(bool)
            edges = np.stack((pending[:, 1]-pending[:, 0], pending[:, 2]-pending[:, 1], pending[:, 0]-pending[:, 2]), 1)
            lengths = np.linalg.norm(edges, axis=-1)
            inner = visible.all(-1)
            split = visible.any(-1) & ~inner & (lengths.max(-1) > resolution)
            final_triangles.append(pending[~split]); final_labels.append(inner[~split])
            active = pending[split]; edge = lengths[split].argmax(-1)
            # Cyclic permutation preserves the authored outward orientation.
            order = (edge[:, None]+np.arange(3)[None]) % 3
            active = np.take_along_axis(active, order[..., None], axis=1)
            middle = (active[:, 0]+active[:, 1])*.5
            pending = np.concatenate((np.stack((active[:, 0], middle, active[:, 2]), 1),
                                      np.stack((middle, active[:, 1], active[:, 2]), 1)))
        if len(pending):
            final_triangles.append(pending); final_labels.append(np.zeros(len(pending), dtype=bool))
        complete=np.concatenate(final_triangles);labels=np.concatenate(final_labels)
        labels=complete_inner_micro_faces(complete,labels,device)
        result.append((complete,labels))
    return result
