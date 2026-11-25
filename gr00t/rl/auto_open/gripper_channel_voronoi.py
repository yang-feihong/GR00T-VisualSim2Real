"""Full-CAD contact-channel volume prototype for OFFLINE preprocessing.

Inner patches own their nearest-surface region. At a shared inner/outer rim,
the inner-facing half-space resolves the equal-distance cone. Thus a side lip
does not place a spherical obstacle across the contact entrance. Original solid
penetration is independent. No production planner imports this prototype yet.
"""
import numpy as np
import warp as wp
from gr00t.rl.pick.root_clearance import _triangle_point


@wp.func
def _robust_closest(mesh: wp.uint64, p: wp.vec3, cap: float):
    query = wp.mesh_query_point_no_sign(mesh, p, cap)
    distance = cap; nearest = p; chosen = int(-1)
    if query.result:
        a = wp.mesh_eval_position(mesh, query.face, 1., 0.)
        b = wp.mesh_eval_position(mesh, query.face, 0., 1.)
        c = wp.mesh_eval_position(mesh, query.face, 0., 0.)
        point = _triangle_point(p, a, b, c)
        actual = wp.length(p-point)
        if actual <= cap:
            distance = actual; nearest = point; chosen = query.face
    # Re-evaluating the returned face gives an ACTUAL geometry point and thus
    # an upper bound. Every better triangle intersects this AABB. Warp's raw
    # barycentric result alone is unreliable on clipped CAD slivers.
    radius = distance+2.e-7
    candidates = wp.mesh_query_aabb(mesh, p-wp.vec3(radius), p+wp.vec3(radius))
    face = int(0)
    while wp.mesh_query_aabb_next(candidates, face):
        a = wp.mesh_eval_position(mesh, face, 1., 0.)
        b = wp.mesh_eval_position(mesh, face, 0., 1.)
        c = wp.mesh_eval_position(mesh, face, 0., 0.)
        point = _triangle_point(p, a, b, c)
        actual = wp.length(p-point)
        if actual < distance-1.e-8:
            distance = actual; nearest = point; chosen = face
        elif actual <= distance+1.e-8 and actual <= cap:
            if chosen < 0 or face < chosen:
                nearest = point; chosen = face
            distance = wp.min(distance, actual)
    return distance, nearest, chosen


@wp.kernel
def _classify(inner: wp.uint64, outer: wp.uint64,
              normals: wp.array(dtype=wp.vec3), points: wp.array(dtype=wp.vec3),
              cap: float, seam: float, labels: wp.array(dtype=wp.int32),
              distances: wp.array2d(dtype=float)):
    i = wp.tid(); p = points[i]
    di, nearest, face = _robust_closest(inner, p, cap)
    do, nearest_outer, outer_face = _robust_closest(outer, p, cap)
    allowed = False
    if face >= 0:
        if di < do-seam:
            allowed = True
        elif di <= do+seam:
            # This only resolves the geometric ownership cone at a shared
            # boundary. No approach-axis threshold or runtime normal gate.
            allowed = wp.dot(p-nearest, normals[face]) >= -1.e-8
    labels[i] = wp.int32(allowed)
    distances[i, 0] = di; distances[i, 1] = do


def classify_contact_channel(inner_triangles, outer_triangles, points, *,
                             device='cpu', cap=.1, seam=1.e-7):
    """Classify spatial points using the full inner/outer CAD, without a slice.

    Work and BVH construction here are offline costs. Far points beyond cap
    receive no contact exemption; margin queries there already pass by distance.
    This function does not certify a complete handle or an articulated path.
    """
    inner_triangles = np.asarray(inner_triangles, dtype=np.float64)
    outer_triangles = np.asarray(outer_triangles, dtype=np.float64)
    points = np.asarray(points, dtype=np.float32)
    if not len(inner_triangles) or not len(outer_triangles):
        raise ValueError('Both inner and non-inner surfaces are required')
    meshes = []
    for triangles in (inner_triangles, outer_triangles):
        positions = wp.array(triangles.astype(np.float32).reshape(-1, 3), dtype=wp.vec3, device=device)
        indices = wp.array(np.arange(triangles.size//3, dtype=np.int32), dtype=wp.int32, device=device)
        meshes.append((positions, indices, wp.Mesh(positions, indices)))
    normals = np.cross(inner_triangles[:,1]-inner_triangles[:,0], inner_triangles[:,2]-inner_triangles[:,0])
    lengths = np.linalg.norm(normals, axis=-1)
    if (lengths<=1.e-30).any():
        raise ValueError('Degenerate inner triangle has no ownership direction')
    normals /= lengths[:,None]
    wn = wp.array(normals.astype(np.float32), dtype=wp.vec3, device=device)
    pp = wp.array(points, dtype=wp.vec3, device=device)
    labels = wp.empty(len(points), dtype=wp.int32, device=device)
    distances = wp.empty((len(points), 2), dtype=float, device=device)
    wp.launch(_classify, dim=len(points), inputs=[meshes[0][2].id, meshes[1][2].id,
              wn, pp, cap, seam, labels, distances], device=device)
    return labels.numpy().astype(bool), distances.numpy()
