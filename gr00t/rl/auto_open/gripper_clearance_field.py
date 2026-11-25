"""Asset-cached conservative distances; constant work per existing handle sample.

All mesh traversal and the surface-sampling certificate happen once on immutable
geometry. Runtime lookup has no loop over gripper triangles. The signed solid
checks in LeverSurfaces remain separate and unchanged.
"""
import hashlib
import os
import tempfile
from pathlib import Path
import numpy as np
import torch
import warp as wp

FIELD_STEP_M = .001
FIELD_CAP_M = .03
NUMERICAL_RESERVE_M = 2.e-6


@wp.struct
class ClearanceField:
    distances: wp.array3d(dtype=float)
    gradients: wp.array3d(dtype=wp.vec3)
    lower: wp.vec3
    step: float
    cap: float


@wp.func
def field_lower_bound(field: ClearanceField, point: wp.vec3):
    local = (point-field.lower)/field.step
    x = int(wp.round(local[0])); y = int(wp.round(local[1])); z = int(wp.round(local[2]))
    distance = field.cap
    if x >= 0 and y >= 0 and z >= 0 and x < field.distances.shape[0] and y < field.distances.shape[1] and z < field.distances.shape[2]:
        node = field.lower+field.step*wp.vec3(float(x), float(y), float(z))
        # Distance to a fixed surface is 1-Lipschitz. Nearest-node subtraction
        # is a lower bound, including at sharp edges and truncated distances.
        distance = field.distances[x, y, z]-wp.length(point-node)-2.e-6
    return distance


@wp.func
def field_gradient(field: ClearanceField, point: wp.vec3):
    local = (point-field.lower)/field.step
    x = int(wp.round(local[0])); y = int(wp.round(local[1])); z = int(wp.round(local[2]))
    gradient = wp.vec3(0.)
    if x >= 0 and y >= 0 and z >= 0 and x < field.distances.shape[0] and y < field.distances.shape[1] and z < field.distances.shape[2]:
        gradient = field.gradients[x, y, z]
    return gradient


@wp.kernel
def _build_field(mesh: wp.uint64, field: ClearanceField):
    x, y, z = wp.tid()
    p = field.lower+field.step*wp.vec3(float(x), float(y), float(z))
    query = wp.mesh_query_point_no_sign(mesh, p, field.cap)
    distance = field.cap; gradient = wp.vec3(0.)
    if query.result:
        nearest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        delta = p-nearest; distance = wp.length(delta)
        if distance > 1.e-8: gradient = delta/distance
    field.distances[x, y, z] = distance
    field.gradients[x, y, z] = gradient


def _atomic_npz(path, **values):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as output:
        temporary = output.name
        np.savez(output, **values)
    os.replace(temporary, path)


def clearance_fields(model, *, complete=False):
    cache_name = "_complete_clearance_fields" if complete else "_clearance_fields"
    if hasattr(model, cache_name): return getattr(model, cache_name)
    from gr00t.rl.auto_open.gripper_wall_clearance import non_inner_surfaces
    from gr00t.rl.apps.runtime_cache import derived_cache_directory
    result = []; storage = []
    surfaces = (model.fixed.vertices.reshape(-1,3,3), model.moving.vertices.reshape(-1,3,3)) if complete else non_inner_surfaces(model)
    for triangles in surfaces:
        array = np.ascontiguousarray(triangles.detach().cpu().numpy(), dtype=np.float32)
        key = hashlib.sha256(b'conservative-nearest-node-v1'+array.tobytes()+repr((FIELD_STEP_M, FIELD_CAP_M)).encode()).hexdigest()
        path = derived_cache_directory('gripper_clearance_field')/(key+'.npz')
        field = ClearanceField(); field.step = FIELD_STEP_M; field.cap = FIELD_CAP_M
        device = str(model.device)
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                field.distances = wp.array(data['distances'], dtype=float, device=device)
                field.gradients = wp.array(data['gradients'], dtype=wp.vec3, device=device)
                field.lower = wp.vec3(*data['lower'].tolist())
        else:
            # The domain extends farther than the cap, including rounding and
            # float32 reserve. Every point outside it is genuinely farther
            # than cap from every triangle, so the default is conservative.
            pad = FIELD_CAP_M+2*FIELD_STEP_M
            low = array.reshape(-1, 3).min(0)-pad
            high = array.reshape(-1, 3).max(0)+pad
            shape = tuple((np.ceil((high-low)/FIELD_STEP_M).astype(int)+1).tolist())
            field.lower = wp.vec3(*low.tolist())
            field.distances = wp.empty(shape, dtype=float, device=device)
            field.gradients = wp.empty(shape, dtype=wp.vec3, device=device)
            points = wp.array(array.reshape(-1, 3), dtype=wp.vec3, device=device)
            indices = wp.array(np.arange(array.size//3, dtype=np.int32), dtype=wp.int32, device=device)
            mesh = wp.Mesh(points, indices)
            wp.launch(_build_field, dim=shape, inputs=[mesh.id, field], device=device)
            _atomic_npz(path, distances=field.distances.numpy(), gradients=field.gradients.numpy(), lower=low)
            storage.append((points, indices, mesh))
        result.append(field)
    setattr(model, cache_name, tuple(result))
    return tuple(result)


def surface_cover_radius(triangles, cloud, tolerance=.0001):
    """Certified upper bound on every triangle point's nearest cloud sample.

    On each subtriangle d(center, cloud)+max|vertex-center| bounds the entire
    subtriangle by the triangle inequality. Refinement only tightens the bound;
    neither dense samples nor the requested tolerance are treated as proof.
    """
    from scipy.spatial import cKDTree
    pending = np.asarray(triangles, dtype=np.float64)
    tree = cKDTree(np.asarray(cloud, dtype=np.float64))
    lower = 0.; final = 0.
    for _ in range(32):
        if not len(pending): break
        center = pending.mean(1)
        distance = tree.query(center)[0]
        lower = max(lower, float(distance.max()))
        upper = distance+np.linalg.norm(pending-center[:, None], axis=-1).max(-1)
        done = upper <= lower+tolerance
        if done.any(): final = max(final, float(upper[done].max()))
        if done.all(): return final+NUMERICAL_RESERVE_M
        active = pending[~done]
        edges = np.stack((active[:, 1]-active[:, 0], active[:, 2]-active[:, 1], active[:, 0]-active[:, 2]), 1)
        edge = np.linalg.norm(edges, axis=-1).argmax(-1)
        order = (edge[:, None]+np.arange(3)[None]) % 3
        active = np.take_along_axis(active, order[..., None], axis=1)
        middle = (active[:, 0]+active[:, 1])*.5
        pending = np.concatenate((np.stack((active[:, 0], middle, active[:, 2]), 1),
                                  np.stack((middle, active[:, 1], active[:, 2]), 1)))
    if len(pending):
        center = pending.mean(1)
        final = max(final, float((tree.query(center)[0]+np.linalg.norm(pending-center[:, None], axis=-1).max(-1)).max()))
    return final+NUMERICAL_RESERVE_M


def lever_cover_radii(lever, rows):
    """Certify the existing sample cloud; never increase its runtime width."""
    from gr00t.rl.apps.runtime_cache import derived_cache_directory
    if hasattr(lever, '_surface_cover_radii'):
        return lever._surface_cover_radii[rows]
    # Prepare the immutable bank once. Testing missing CUDA entries and copying
    # row IDs to CPU inside every hot query would introduce synchronization.
    radii=[]
    for owner in range(len(lever.points)):
        index = int(lever.root_target_indices[owner])
        triangles = lever.capture_triangles[index][lever.capture_triangle_mask[index]].detach().cpu().numpy()
        cloud = lever.points[owner, :int(lever.length[owner])].detach().cpu().numpy()
        key = hashlib.sha256(b'triangle-cloud-cover-v1'+np.ascontiguousarray(triangles).tobytes()+np.ascontiguousarray(cloud).tobytes()).hexdigest()
        path = derived_cache_directory('handle_surface_cover')/(key+'.npz')
        if path.exists():
            with np.load(path, allow_pickle=False) as data: radius = float(data['radius'])
        else:
            radius = surface_cover_radius(triangles, cloud)
            _atomic_npz(path, radius=np.array(radius))
        radii.append(radius)
    lever._surface_cover_radii=lever.points.new_tensor(radii)
    return lever._surface_cover_radii[rows]
