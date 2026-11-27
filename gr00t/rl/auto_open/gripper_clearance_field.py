"""Shared field data and surface-cover certificates for geometry audit tools.

The online grasp planner uses direct contact queries and does not build fields.
"""
import os
import tempfile
import numpy as np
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


def _atomic_npz(path, **values):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as output:
        temporary = output.name
        np.savez(output, **values)
    os.replace(temporary, path)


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
