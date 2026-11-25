"""Explicit inner-cavity surface labels and clearance of every other hand face.

The asset is partitioned once, independently of handles and seeds. Interior
convex-decomposition faces are removed before labeling: they are not physical
surfaces. The cavity includes its back wall, not just the opposing finger pads.
"""
import hashlib
import inspect
import os
import tempfile
from pathlib import Path
import numpy as np
import torch
import warp as wp

NON_INNER_CLEARANCE_M = .01
# Convex decomposition in the deployed asset leaves sub-micron to 3um joints.
# Define the assembled skin at 10um resolution, independently of the 10mm
# handle constraint. Collision/penetration still use the original solids.
SKIN_RESOLUTION_M = 1.e-5


def _clip(poly, normal, offset, inside):
    values = poly @ normal + offset
    keep = values <= 0 if inside else values > 0
    points = []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if keep[i]:
            points.append(poly[i])
        if keep[i] != keep[j]:
            points.append(poly[i] + (poly[j] - poly[i]) * values[i] / (values[i] - values[j]))
    return np.asarray(points).reshape(-1, 3)


def union_surface_triangles(parts, *, resolution=SKIN_RESOLUTION_M):
    """Retain surfaces whose outward 10um segment is free of other parts.

    Clip the *entire face*, not just its centroid. A nearby opposing part makes
    the intervening face a decomposition seam. Co-oriented external skins
    remain exposed. Retained vertices stay on their original surface planes.
    """
    from scipy.spatial import ConvexHull
    parts = [np.asarray(p, dtype=np.float64) for p in parts]
    hulls = [ConvexHull(p) for p in parts]
    bounds = [(p.min(0), p.max(0)) for p in parts]
    extrusion_cache = {}
    triangles = []
    for owner, (points, hull) in enumerate(zip(parts, hulls)):
        for face, equation in zip(hull.simplices, hull.equations):
            tri = points[face].copy()
            if np.dot(np.cross(tri[1]-tri[0], tri[2]-tri[0]), equation[:3]) < 0:
                tri = tri[[0, 2, 1]]
            fragments = [tri]
            low, high = tri.min(0), tri.max(0)
            for other, other_hull in enumerate(hulls):
                if owner == other or np.any(high+resolution < bounds[other][0]) or np.any(low-resolution > bounds[other][1]):
                    continue
                # Test the whole outward segment, rather than its endpoint.
                # A thin assembly sliver can be entered and exited before
                # 10um; a single endpoint probe incorrectly retains its seam.
                direction=equation[:3]
                key=(other,tuple(np.round(direction,12)))
                if key not in extrusion_cache:
                    prism=np.concatenate((parts[other],parts[other]-direction*resolution))
                    planes=ConvexHull(prism).equations.copy()
                    extrusion_cache[key]=planes
                planes=extrusion_cache[key]
                remaining = []
                for poly in fragments:
                    values = poly @ planes[:, :3].T + planes[:, 3]
                    # A co-oriented coincident supporting plane is already
                    # exterior to the union. Preserve it exactly; shrinking
                    # every clipping halfspace instead creates nanometre-wide
                    # artificial strips along otherwise internal joints.
                    coplanar=(np.abs(values).max(0)<1.e-10)&((planes[:,:3]@direction)>.99999)
                    if coplanar.any():
                        remaining.append(poly)
                        continue
                    if np.any(values.min(0) > 1.e-12):
                        remaining.append(poly)
                        continue
                    if np.all(values.max(0) <= 0):
                        continue
                    pending = poly
                    for plane in planes:
                        offset=plane[3]
                        outside = _clip(pending, plane[:3], offset, False)
                        if len(outside) >= 3:
                            remaining.append(outside)
                        pending = _clip(pending, plane[:3], offset, True)
                        if len(pending) < 3:
                            break
                fragments = remaining
                if not fragments:
                    break
            for poly in fragments:
                for j in range(1, len(poly)-1):
                    t = poly[[0, j, j+1]]
                    if np.linalg.norm(np.cross(t[1]-t[0], t[2]-t[0])) > 1.e-14:
                        triangles.append(t)
    return np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)


@wp.kernel
def _label_cavity(mesh: wp.uint64, faces: wp.array(dtype=wp.vec3),
                  source_x: float, source_z: float, lateral_low: float,
                  lateral_high: float, inner: wp.array(dtype=wp.int32)):
    i = wp.tid()
    a = faces[3*i]; b = faces[3*i+1]; c = faces[3*i+2]
    center = (a+b+c)/3.
    normal = wp.normalize(wp.cross(b-a, c-a))
    okay = True
    for j in range(4):
        point = center
        if j == 1: point = .9*a+.1*center
        if j == 2: point = .9*b+.1*center
        if j == 3: point = .9*c+.1*center
        origin = wp.vec3(source_x, point[1], source_z)
        delta = point-origin
        distance = wp.length(delta)
        if point[1] < lateral_low or point[1] > lateral_high:
            okay = False
        # This is an asset surface label, not a runtime normal threshold.
        # Axial back-wall faces can qualify; outer tips cannot face this source.
        if wp.dot(normal, origin-point) <= 1.e-8 or distance <= 1.e-7:
            okay = False
        else:
            hit = wp.mesh_query_ray(mesh, origin, delta/distance, distance+2.e-6)
            if not hit.result:
                okay = False
            elif wp.abs(hit.t-distance) > 2.e-6:
                okay = False
    inner[i] = 0
    if okay: inner[i] = 1


def cavity_face_labels(fixed, moving, source_xz, lateral_bounds, device='cpu'):
    """Label cavity-visible skin in a reference open pose; fail closed elsewhere.

    Source is a transverse line inside the actual pocket. All four interior
    samples of a face must face that line and be directly visible from it.
    Uncertain/partially visible faces stay non-inner and retain the 1cm rule.
    """
    triangles = np.concatenate((fixed, moving))
    points = wp.array(triangles.astype(np.float32).reshape(-1, 3), dtype=wp.vec3, device=device)
    indices = wp.array(np.arange(len(triangles)*3, dtype=np.int32), dtype=wp.int32, device=device)
    mesh = wp.Mesh(points, indices)
    labels = wp.zeros(len(triangles), dtype=wp.int32, device=device)
    wp.launch(_label_cavity, dim=len(triangles), inputs=[mesh.id, points,
        *source_xz, *lateral_bounds, labels], device=device)
    values = labels.numpy().astype(bool)
    return values[:len(fixed)], values[len(fixed):]


def _height_at(triangles, x, y, upper):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    v, w = b-a, c-a
    d = np.array([x, y])-a[:, :2]
    den = v[:, 0]*w[:, 1]-v[:, 1]*w[:, 0]
    good = np.abs(den) > 1.e-14
    u = np.divide(d[:, 0]*w[:, 1]-d[:, 1]*w[:, 0], den, out=np.zeros(len(den)), where=good)
    t = np.divide(v[:, 0]*d[:, 1]-v[:, 1]*d[:, 0], den, out=np.zeros(len(den)), where=good)
    good &= (u >= -1.e-8) & (t >= -1.e-8) & (u+t <= 1+1.e-8)
    if not good.any():
        raise ValueError('Cannot locate the physical gripper cavity')
    z = a[good, 2]+u[good]*v[good, 2]+t[good]*w[good, 2]
    return z.max() if upper else z.min()


def non_inner_surfaces(model):
    """Cache physical surface partition, including wrist/TCP fixed colliders."""
    if hasattr(model, '_non_inner_surfaces'):
        return model._non_inner_surfaces
    from gr00t.rl.auto_open.joint_grasp import rotate
    from gr00t.rl.apps.runtime_cache import derived_cache_directory
    cpu = lambda t: t.detach().cpu().numpy()
    from gr00t.rl.auto_open import gripper_cavity_partition as partition
    identity = hashlib.sha256(b'physical-cavity-partition-v3'+partition.__file__.encode()+Path(partition.__file__).read_bytes())
    for value in [*model.fixed_parts, *model.moving_parts, model.fixed_triangles,
                  model.pivot, model.moving_q, model.axis]:
        array = np.ascontiguousarray(cpu(value), dtype=np.float64)
        identity.update(str(array.shape).encode()); identity.update(array.tobytes())
    identity.update(repr(model.reference_angle).encode())
    cache = derived_cache_directory('gripper_wall_partition') / (identity.hexdigest()+'.npz')
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            fixed, moving, fm, mm, source = [saved[k] for k in
                ('fixed', 'moving', 'fixed_inner', 'moving_inner', 'source')]
        model._inner_wall_debug = (fixed, moving, fm, mm, tuple(source))
        model._non_inner_surfaces = tuple(torch.as_tensor(t[~mask].copy(),
            device=model.device, dtype=torch.float32).contiguous()
            for t, mask in [(fixed, fm), (moving, mm)])
        return model._non_inner_surfaces
    skin_cache=assembled_skin_cache(model)
    if skin_cache.exists():
        with np.load(skin_cache,allow_pickle=False) as saved:
            fixed,moving=saved['fixed'],saved['moving']
    else:
        fixed = union_surface_triangles([cpu(p) for p in model.fixed_parts])
        moving = union_surface_triangles([cpu(p) for p in model.moving_parts])
        with tempfile.NamedTemporaryFile(dir=skin_cache.parent,suffix='.npz',delete=False) as temporary:
            skin_temporary=temporary.name
            np.savez(temporary,fixed=fixed,moving=moving)
        os.replace(skin_temporary,skin_cache)
    # Use the same open pose as the reviewed cavity illustration; labels remain
    # attached to their rigid bodies as the jaw subsequently rotates.
    angle = model.pivot.new_tensor([-.35])
    turn = model.moving_pose(angle)[0]
    mt = rotate(turn, torch.as_tensor(moving, device=model.device))+model.pivot
    mt = cpu(mt)
    pads = cpu(model.fixed_triangles).reshape(-1, 3)
    x = float((pads[:, 0].min()+pads[:, 0].max())/2)
    bottom = _height_at(fixed, x, 0., True)
    top = _height_at(mt, x, 0., False)
    if top <= bottom:
        raise ValueError('Reference gripper pose has no open inner cavity')
    z = float((bottom+top)/2)
    (fixed,fm),(mt,mm)=partition.partition_cavity(fixed,mt,
        (float(pads[:,0].min()-.25*np.ptp(pads[:,0])),float(pads[:,0].max()-.001)),
        (float(pads[:,1].min()),float(pads[:,1].max())),device=str(model.device),
        fixed_floor_max_z=float(pads[:,2].max()))
    inverse=turn.clone();inverse[1:]*=-1
    moving=cpu(rotate(inverse,torch.as_tensor(mt,device=model.device)-model.pivot))
    if not fm.any() or not mm.any():
        raise ValueError('Could not label both inner gripper walls')
    model._inner_wall_debug = (fixed, moving, fm, mm, (x, z))
    with tempfile.NamedTemporaryFile(dir=cache.parent, suffix='.npz', delete=False) as temporary:
        name = temporary.name
        np.savez(temporary, fixed=fixed, moving=moving, fixed_inner=fm,
                 moving_inner=mm, source=np.array([x, z]))
    os.replace(name, cache)
    result = tuple(torch.as_tensor(t[~mask].copy(), device=model.device,
        dtype=torch.float32).contiguous() for t, mask in [(fixed, fm), (moving, mm)])
    model._non_inner_surfaces = result
    return result


def assembled_skin_cache(model):
    """Separate geometry-only cache from the evolving offline cavity labels."""
    from gr00t.rl.apps.runtime_cache import derived_cache_directory
    identity=hashlib.sha256((inspect.getsource(union_surface_triangles)+inspect.getsource(_clip)+repr(SKIN_RESOLUTION_M)).encode())
    for value in [*model.fixed_parts,*model.moving_parts]:
        array=np.ascontiguousarray(value.detach().cpu().numpy(),dtype=np.float64)
        identity.update(str(array.shape).encode());identity.update(array.tobytes())
    return derived_cache_directory('gripper_assembled_skin')/(identity.hexdigest()+'.npz')


def non_inner_clearance(lever, rows, model, positions, orientations, angles):
    """Sampled cavity-aware soft route field; never a rejection predicate."""
    return lever.gaps(rows,model,positions,orientations,angles,
        maximum_distance=.003,return_non_inner=True)[4]


def exact_non_inner_clearance(lever, rows, model, positions, orientations, angles):
    """Exact triangle distances to both non-inner skins, capped just above 1cm."""
    from gr00t.rl.pick.root_clearance import triangle_surface_clearance
    from gr00t.rl.auto_open.joint_grasp import rotate, _quat_multiply
    fixed, moving = non_inner_surfaces(model)
    target = lever.root_target_geometry(rows)
    # Subtract large world origins before publishing float32 query transforms.
    offset = positions-lever.pose[rows, :3]
    cap = NON_INNER_CLEARANCE_M + .0001 + SKIN_RESOLUTION_M
    fg = triangle_surface_clearance(target, offset, orientations, fixed, maximum_distance_m=cap)
    mp = offset+rotate(orientations, model.pivot)
    mq = _quat_multiply(orientations, model.moving_pose(angles))
    mg = triangle_surface_clearance(target, mp, mq, moving, maximum_distance_m=cap)
    # A conservative allowance for the asset-skin resolution strengthens, rather
    # than relaxes, the 10mm physical separation requirement.
    return torch.minimum(fg, mg)-SKIN_RESOLUTION_M
