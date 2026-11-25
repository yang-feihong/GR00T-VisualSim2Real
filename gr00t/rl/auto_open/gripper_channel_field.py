"""Opt-in experimental channel cache; no production gate imports this module.

The node field is a conservative bound for an explicitly defined voxel-channel
model. That does NOT prove the voxel model matches the intended CAD channel.
Geometry/model validation and planner replay remain separate requirements.
"""
import hashlib
from pathlib import Path
import numpy as np
import warp as wp
from gr00t.rl.auto_open.gripper_clearance_field import (
    ClearanceField, FIELD_STEP_M, FIELD_CAP_M, _atomic_npz)


def channel_node_bounds(protected, outer_distance, step, *, margin=.01, cap=.03):
    """Lower bounds for max(d_outer, margin + signed_distance(channel)).

    The channel is the union of closed cubes of side `step` whose centres are
    marked protected. Inside, distance to outside centres minus the half voxel
    diagonal bounds distance to the complement cubes. Outside, negated distance
    to inside centres bounds signed distance to the channel cubes. The actual
    signed-distance function is 1-Lipschitz, enabling the existing node lookup.
    Original solids are checked independently by the original planner.
    """
    from scipy.ndimage import distance_transform_edt
    protected = np.asarray(protected, dtype=bool)
    if protected.shape != np.shape(outer_distance):
        raise ValueError('Channel and outer-distance grids must have the same shape')
    if not protected.any():
        signed_lower = np.full(protected.shape, -cap)
    else:
        padded = np.pad(protected, 1, constant_values=False)
        inside = distance_transform_edt(padded)[1:-1,1:-1,1:-1]*step
        outside = distance_transform_edt(~protected)*step
        signed_lower = np.where(protected, inside-np.sqrt(3.)*step*.5, -outside)
    return np.minimum(cap, np.maximum(outer_distance, margin+signed_lower)).astype(np.float32)


def channel_clearance_fields(model, *, progress=None):
    """Build/load experimental fields with the same hot-query representation.

    BVH traversal and voxel construction here are cache preparation only.
    Existing runtime kernels still read one scalar and one gradient per side.
    No additional search candidates, samples, or trajectory knots are added.
    """
    if hasattr(model, '_channel_clearance_fields'):
        return model._channel_clearance_fields
    from gr00t.rl.auto_open import gripper_channel_voronoi as channel
    from gr00t.rl.pick import root_clearance
    from gr00t.rl.auto_open.gripper_wall_clearance import non_inner_surfaces
    from gr00t.rl.apps.runtime_cache import derived_cache_directory
    non_inner_surfaces(model)
    fixed, moving, fi, mi, _ = model._inner_wall_debug
    fields = []; paths = []
    for side, (triangles, inner) in enumerate(((fixed, fi), (moving, mi))):
        triangles = np.ascontiguousarray(triangles, dtype=np.float64)
        identity = hashlib.sha256(b'voxel-channel-bound-v1'+Path(channel.__file__).read_bytes()
            +Path(__file__).read_bytes()+Path(root_clearance.__file__).read_bytes()
            +triangles.tobytes()+inner.tobytes()
            +repr((FIELD_STEP_M, FIELD_CAP_M)).encode())
        path = derived_cache_directory('gripper_channel_field')/(identity.hexdigest()+'.npz')
        if not path.exists():
            pad = FIELD_CAP_M+2*FIELD_STEP_M
            low = triangles.reshape(-1,3).min(0)-pad
            high = triangles.reshape(-1,3).max(0)+pad
            shape = tuple((np.ceil((high-low)/FIELD_STEP_M).astype(int)+1).tolist())
            count = int(np.prod(shape))
            protected = np.empty(count, dtype=bool)
            outer = np.empty(count, dtype=np.float32)
            for begin in range(0, count, 262144):
                end = min(begin+262144, count)
                indices = np.column_stack(np.unravel_index(np.arange(begin,end), shape))
                points = low+indices*FIELD_STEP_M
                labels, distances = channel.classify_contact_channel(
                    triangles[inner], triangles[~inner], points,
                    device=str(model.device), cap=FIELD_CAP_M)
                protected[begin:end] = labels
                outer[begin:end] = distances[:,1]
                if progress is not None:
                    progress(dict(side=side, completed=end, total=count))
            values = channel_node_bounds(protected.reshape(shape), outer.reshape(shape), FIELD_STEP_M)
            gradient = np.stack(np.gradient(values, FIELD_STEP_M), -1).astype(np.float32)
            _atomic_npz(path, distances=values, gradients=gradient, lower=low,
                        protected=protected.reshape(shape), outer_distance=outer.reshape(shape))
        with np.load(path, allow_pickle=False) as data:
            field = ClearanceField()
            field.step = FIELD_STEP_M; field.cap = FIELD_CAP_M
            field.lower = wp.vec3(*data['lower'].tolist())
            field.distances = wp.array(data['distances'], dtype=float, device=str(model.device))
            field.gradients = wp.array(data['gradients'], dtype=wp.vec3, device=str(model.device))
        fields.append(field)
        paths.append(str(path))
    model._channel_clearance_fields = tuple(fields)
    model._channel_field_cache_paths = tuple(paths)
    return model._channel_clearance_fields
