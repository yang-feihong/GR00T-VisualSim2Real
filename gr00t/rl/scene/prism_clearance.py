"""Continuous triangle clipping against finite-width clearance prisms.

BVHs limit candidate triangles; clipping checks the prism interior, including
obstacles between its center and boundary planes. No sampled ray fallback.
"""
import math
import torch
import warp as wp
from gr00t.rl.robot_control.precision import planning_tensor, collision_tensor
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

Polygon = wp.mat(shape=(12, 3), dtype=wp.float32)

@wp.func
def _clip(poly: Polygon, count: int, component: int, bound: float, upper: int):
    output = Polygon()
    size = int(0)
    if count > 0:
        previous = wp.vec3(poly[count-1, 0], poly[count-1, 1], poly[count-1, 2])
        previous_inside = previous[component] >= bound
        if upper != 0:
            previous_inside = previous[component] <= bound
        for i in range(count):
            current = wp.vec3(poly[i, 0], poly[i, 1], poly[i, 2])
            inside = current[component] >= bound
            if upper != 0:
                inside = current[component] <= bound
            if inside != previous_inside:
                t = (bound-previous[component])/(current[component]-previous[component])
                point = previous+t*(current-previous)
                output[size, 0] = point[0]
                output[size, 1] = point[1]
                output[size, 2] = point[2]
                size += 1
            if inside:
                output[size, 0] = current[0]
                output[size, 1] = current[1]
                output[size, 2] = current[2]
                size += 1
            previous = current
            previous_inside = inside
    return output, size

@wp.kernel
def _query(meshes: wp.array(dtype=wp.uint64), present: wp.array(dtype=wp.int32), stride: int,
           centers: wp.array(dtype=wp.vec3), axials: wp.array(dtype=wp.vec3),
           sides: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3),
           lower: wp.array(dtype=wp.vec3), upper: wp.array(dtype=wp.vec3),
           distances: wp.array(dtype=float)):
    i = wp.tid()
    row = i // stride
    distances[i] = wp.inf
    lo, hi = lower[i], upper[i]
    if present[row] != 0 and lo[0] < hi[0] and lo[1] < hi[1] and lo[2] < hi[2]:
        mesh = meshes[row]
        origin, axial, side, normal = centers[i], axials[i], sides[i], normals[i]
        aabb_lo = wp.vec3(wp.inf, wp.inf, wp.inf)
        aabb_hi = wp.vec3(-wp.inf, -wp.inf, -wp.inf)
        for j in range(8):
            a, b, c = lo[0], lo[1], lo[2]
            if j & 1:
                a = hi[0]
            if j & 2:
                b = hi[1]
            if j & 4:
                c = hi[2]
            point = origin+a*axial+b*side+c*normal
            aabb_lo = wp.min(aabb_lo, point)
            aabb_hi = wp.max(aabb_hi, point)
        nearest = float(wp.inf)
        query = wp.mesh_query_aabb(mesh, aabb_lo, aabb_hi)
        face = int(0)
        while wp.mesh_query_aabb_next(query, face):
            poly = Polygon()
            for k in range(3):
                u, v = float(0.0), float(0.0)
                if k == 0:
                    u = 1.0
                if k == 1:
                    v = 1.0
                point = wp.mesh_eval_position(mesh, face, u, v)-origin
                poly[k, 0] = wp.dot(point, axial)
                poly[k, 1] = wp.dot(point, side)
                poly[k, 2] = wp.dot(point, normal)
            # Tangencies at the outer prism boundary are not interior overlap.
            interior = bool(True)
            for component in range(3):
                minimum = wp.min(poly[0, component], wp.min(poly[1, component], poly[2, component]))
                maximum = wp.max(poly[0, component], wp.max(poly[1, component], poly[2, component]))
                if maximum <= lo[component]+1.0e-7 or minimum >= hi[component]-1.0e-7:
                    interior = False
            if interior:
                count = int(3)
                for component in range(3):
                    poly, count = _clip(poly, count, component, lo[component], 0)
                    poly, count = _clip(poly, count, component, hi[component], 1)
                for k in range(count):
                    nearest = wp.min(nearest, wp.max(0.0, poly[k, 1]))
        # Catch a solid enclosing the entire initial target-width prism, whose
        # boundary triangles may all lie outside the queried box.
        interior_point = origin+0.5*(lo[0]+hi[0])*axial+0.5*lo[1]*side+0.5*(lo[2]+hi[2])*normal
        containment = wp.mesh_query_point(mesh, interior_point, wp.inf)
        if containment.result and containment.sign < 0.0:
            closest = wp.mesh_eval_position(mesh, containment.face, containment.u, containment.v)
            if wp.length(closest-interior_point) > 1.0e-6:
                nearest = 0.0
        distances[i] = nearest


def prism_clearance(geometry, centers, axial, side, normal, lower, upper):
    """Nearest outward coordinate of an obstacle anywhere in each full prism.

    Axes are orthonormal world vectors; local coordinates are (axial, outward,
    plane-normal). Negative outward bounds include the initial target prism.
    Supports static, rigid batched, and composite geometry with presence masks.
    """
    if hasattr(geometry, 'components'):
        return torch.stack([prism_clearance(g, centers, axial, side, normal, lower, upper)
                            for g in geometry.components]).amin(0)
    if hasattr(geometry, 'source') and hasattr(geometry, 'origin'):
        return prism_clearance(geometry.source, planning_tensor(centers)-planning_tensor(geometry.origin),
                               axial, side, normal, lower, upper)
    shape = centers.shape[:-1]
    dtype = centers.dtype
    device = centers.device
    centers = planning_tensor(centers)
    axes = [planning_tensor(v).expand_as(centers) for v in (axial, side, normal)]
    if hasattr(geometry, 'mesh_ids'):
        if len(geometry.mesh_ids) != shape[0]:
            raise ValueError('Prism batch must match scene batch')
        inverse = geometry.orientations.reshape(shape[0], *((1,)*(len(shape)-1)), 4).clone()
        inverse[..., 1:] *= -1
        centers = _quat_rotate(inverse, centers-geometry.origins.reshape(shape[0], *((1,)*(len(shape)-1)), 3))
        axes = [_quat_rotate(inverse, v) for v in axes]
        meshes, present = geometry.mesh_ids, geometry.present
    elif hasattr(geometry, 'mesh'):
        meshes = torch.full((shape[0],), geometry.mesh.id, dtype=torch.int64, device=device)
        present = torch.ones(shape[0], dtype=torch.int32, device=device)
    else:
        raise TypeError('Prism clearance requires collision BVHs; rays cannot prove a volume clear')
    packed = [wp.from_torch(collision_tensor(v.reshape(-1, 3)), dtype=wp.vec3)
              for v in (centers, *axes, lower, upper)]
    distances = torch.empty(math.prod(shape), dtype=torch.float32, device=device)
    wp.launch(_query, dim=len(distances), inputs=[wp.from_torch(meshes, dtype=wp.uint64),
              wp.from_torch(present), math.prod(shape[1:]), *packed, wp.from_torch(distances)],
              device=str(device), stream=wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type=='cuda' else None)
    return distances.reshape(shape).to(dtype)
