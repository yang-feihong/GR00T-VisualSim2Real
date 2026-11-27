"""GPU containment of the complete convex collision-hull projection.

Vertex rays alone miss concave edges and holes. We additionally reject any
support boundary entering the projected hull interior. Static mesh topology is
cached per shared room; no environment/candidate Python loops run at query time.
"""

import torch
import warp as wp

from gr00t.rl.robot_control.planning_geometry import _quat_rotate
from gr00t.rl.scene.support_surfaces import _upward_face_mask, support_rays


@wp.func
def _cross(a: wp.vec2d, b: wp.vec2d):
    return a[0] * b[1] - a[1] * b[0]


@wp.kernel
def _hulls(points: wp.array2d(dtype=wp.vec2d), counts: wp.array(dtype=int),
           hull: wp.array2d(dtype=wp.vec2d), sizes: wp.array(dtype=int)):
    row = wp.tid()
    n = counts[row]
    k = int(0)
    for i in range(n):
        p = points[row, i]
        while k >= 2:
            if _cross(hull[row, k-1] - hull[row, k-2], p - hull[row, k-1]) > wp.float64(1e-16):
                break
            k -= 1
        hull[row, k] = p
        k += 1
    lower = k + 1
    for j in range(n-2, -1, -1):
        p = points[row, j]
        while k >= lower:
            if _cross(hull[row, k-1] - hull[row, k-2], p - hull[row, k-1]) > wp.float64(1e-16):
                break
            k -= 1
        hull[row, k] = p
        k += 1
    sizes[row] = wp.max(k-1, 0)


@wp.func
def _rotate(q: wp.vec4d, p: wp.vec3d):
    v = wp.vec3d(q[1], q[2], q[3])
    c = wp.cross(v, p)
    return p + wp.float64(2.0) * (q[0] * c + wp.cross(v, c))


@wp.func
def _side_covered(mesh: wp.uint64, face_ids: wp.array(dtype=int), face_offset: wp.int64,
                  identity: wp.int64, a: wp.vec2d, b: wp.vec2d,
                  local_a: wp.vec3d, local_b: wp.vec3d, frame: wp.vec4d,
                  origin: wp.vec3d, anchor: wp.vec3d, lower: wp.float64,
                  upper: wp.float64, side: wp.float64):
    # Cover the clipped segment with intervals from support triangles whose
    # interiors extend onto this side. This removes false boundaries caused
    # by mesh seams, T-junctions and overlapping tabletop meshes.
    delta = b-a
    outward = side * wp.vec2d(delta[1], -delta[0])
    la = local_a + lower * (local_b-local_a)
    lb = local_a + upper * (local_b-local_a)
    pad = wp.vec3(0.007, 0.007, 0.007)
    box_lo = wp.min(wp.vec3(la), wp.vec3(lb))-pad
    box_hi = wp.max(wp.vec3(la), wp.vec3(lb))+pad
    cursor = lower
    while cursor < upper-wp.float64(1e-10):
        farthest = cursor
        query = wp.mesh_query_aabb(mesh, box_lo, box_hi)
        face = int(0)
        while wp.mesh_query_aabb_next(query, face):
            if wp.int64(face_ids[face_offset+wp.int64(face)]) != identity:
                continue
            va = _rotate(frame, wp.vec3d(wp.mesh_eval_position(mesh, face, 1.0, 0.0))) + origin-anchor
            vb = _rotate(frame, wp.vec3d(wp.mesh_eval_position(mesh, face, 0.0, 1.0))) + origin-anchor
            vc = _rotate(frame, wp.vec3d(wp.mesh_eval_position(mesh, face, 0.0, 0.0))) + origin-anchor
            if wp.min(va[2], wp.min(vb[2], vc[2])) > wp.float64(0.006) or wp.max(va[2], wp.max(vb[2], vc[2])) < wp.float64(-0.006):
                continue
            t0, t1 = lower, upper
            eligible = int(1)
            for j in range(3):
                start, end = va, vb
                if j == 1:
                    start, end = vb, vc
                elif j == 2:
                    start, end = vc, va
                edge = wp.vec2d(end[0]-start[0], end[1]-start[1])
                value = _cross(edge, a-wp.vec2d(start[0], start[1]))
                slope = _cross(edge, delta)
                if wp.abs(slope) < wp.float64(1e-14):
                    if value < wp.float64(-1e-12):
                        eligible = 0
                    elif wp.abs(value) <= wp.float64(1e-12) and _cross(edge, outward) <= wp.float64(0.0):
                        eligible = 0
                elif slope > wp.float64(0.0):
                    t0 = wp.max(t0, -value/slope)
                else:
                    t1 = wp.min(t1, -value/slope)
            if eligible != 0 and t0 <= cursor+wp.float64(1e-10) and t1 > farthest:
                farthest = t1
        if farthest <= cursor+wp.float64(1e-10):
            return False
        cursor = farthest
    return True


@wp.kernel
def _boundary_intrusion(
    hull: wp.array2d(dtype=wp.vec2d), sizes: wp.array(dtype=int), choices: int,
    edges: wp.array2d(dtype=wp.vec3d), ids: wp.array(dtype=wp.int64),
    starts: wp.array(dtype=wp.int64), counts: wp.array(dtype=wp.int64),
    scenes: wp.array(dtype=wp.int64), origins: wp.array(dtype=wp.vec3d),
    frames: wp.array(dtype=wp.vec4d), anchors: wp.array(dtype=wp.vec3d),
    support_ids: wp.array(dtype=wp.int64), present: wp.array(dtype=int),
    meshes: wp.array(dtype=wp.uint64), face_ids: wp.array(dtype=int),
    face_offsets: wp.array(dtype=wp.int64), invalid: wp.array(dtype=int),
):
    pose, index = wp.tid()
    row = pose // choices
    scene = scenes[row]
    if present[row] == 0 or index >= counts[scene] or sizes[pose] < 3:
        return
    edge = starts[scene] + wp.int64(index)
    if ids[edge] != support_ids[row]:
        return
    a3 = _rotate(frames[row], edges[edge, 0]) + origins[row] - anchors[row]
    b3 = _rotate(frames[row], edges[edge, 1]) + origins[row] - anchors[row]
    # Match the same 6mm flat support band as placement surface admission.
    if wp.min(a3[2], b3[2]) > wp.float64(0.006) or wp.max(a3[2], b3[2]) < wp.float64(-0.006):
        return
    a, b = wp.vec2d(a3[0], a3[1]), wp.vec2d(b3[0], b3[1])
    lower, upper = wp.float64(0.0), wp.float64(1.0)
    inside = int(1)
    for i in range(sizes[pose]):
        p = hull[pose, i]
        d = hull[pose, (i+1) % sizes[pose]] - p
        # Numerical boundary tolerance, not a physical overhang margin.
        threshold = wp.float64(1e-9) * wp.length(d)
        value = _cross(d, a-p) - threshold
        slope = _cross(d, b-a)
        if wp.abs(slope) < wp.float64(1e-20):
            if value <= wp.float64(0.0):
                inside = 0
        elif slope > wp.float64(0.0):
            lower = wp.max(lower, -value/slope)
        else:
            upper = wp.min(upper, -value/slope)
    if inside != 0 and lower < upper:
        left = _side_covered(meshes[row], face_ids, face_offsets[row], support_ids[row], a, b,
            edges[edge, 0], edges[edge, 1], frames[row], origins[row], anchors[row], lower, upper, wp.float64(-1.0))
        right = _side_covered(meshes[row], face_ids, face_offsets[row], support_ids[row], a, b,
            edges[edge, 0], edges[edge, 1], frames[row], origins[row], anchors[row], lower, upper, wp.float64(1.0))
        if not left or not right:
            wp.atomic_max(invalid, pose, 1)


def _launch(kernel, dim, inputs, device):
    wp.launch(kernel, dim=dim, inputs=inputs, device=str(device),
              **({'stream': wp.stream_from_torch(torch.cuda.current_stream(device))}
                 if device.type == 'cuda' else {}))


def _mesh_boundary(geometry):
    cached = getattr(geometry, '_placement_support_boundary', None)
    if cached is not None:
        return cached
    faces = geometry.faces.reshape(-1, 3).long()
    keep = _upward_face_mask(geometry.points, faces)
    ids = geometry.support_ids[keep].long()
    triangles = geometry.points[faces[keep]].double()
    # Weld coincident seam vertices and discard duplicate triangles before
    # finding boundary edges. Include support identity in every topology key.
    xyz, inverse = torch.unique((triangles / 1e-7).round().long().reshape(-1, 3), dim=0, return_inverse=True)
    indices = inverse.reshape(-1, 3)
    unique = torch.unique(torch.cat((ids[:, None], indices.sort(-1).values), -1), dim=0)
    indices, ids = unique[:, 1:], unique[:, 0]
    pairs = indices[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2).sort(-1).values
    keys, counts = torch.unique(torch.cat((ids.repeat_interleave(3)[:, None], pairs), -1), dim=0, return_counts=True)
    # Non-manifold boundaries are kept conservatively rather than hidden.
    keys = keys[counts != 2]
    cached = (xyz[keys[:, 1:]].double() * 1e-7, keys[:, 0].contiguous())
    geometry._placement_support_boundary = cached
    return cached


def _boundary_bank(geometries):
    """Pack immutable shared-room topology once, independent of selected rows."""
    cache = getattr(geometries[0], '_placement_boundary_banks', None)
    if cache is None:
        cache = geometries[0]._placement_boundary_banks = {}
    key = tuple(id(part) for part in geometries)
    if key not in cache:
        boundaries = [_mesh_boundary(part) for part in geometries]
        edges = torch.cat([edges for edges, _ in boundaries]).contiguous()
        ids = torch.cat([ids for _, ids in boundaries]).contiguous()
        counts = torch.tensor([len(edges) for edges, _ in boundaries], device=edges.device, dtype=torch.long)
        cache[key] = edges, ids, counts, counts.cumsum(0)-counts, max(len(edges) for edges, _ in boundaries)
    return cache[key]


def _room_layer(geometry):
    # Scene composition always places the immutable room before props/basket.
    while hasattr(geometry, 'components'):
        geometry = geometry.components[0]
    return geometry


def external_footprint_inside(geometry, world, mask, destination, surface):
    """Certify the full convex footprint, including support concavities/holes."""
    geometry = _room_layer(geometry)
    count, choices, vertices = world.shape[:3]
    anchor = destination.clone()
    anchor[:, 2] = surface
    origins = world.clone()
    origins[..., 2] = surface[:, None, None] + .02
    # Query anchor and every hull vertex together in each environment.
    probes = torch.cat((anchor[:, None], origins.flatten(1, 2)), 1)
    probes[:, 0, 2] += .02
    targets = probes.clone()
    targets[..., 2] = surface[:, None] - .02
    hit, normal, _ = support_rays(geometry, probes, targets)
    identities = geometry.last_hit_support_ids
    supported = (identities[:, 1:] == identities[:, :1]) & (identities[:, :1] >= 0)
    supported &= (normal[:, 1:, 2] > .97) & ((hit[:, 1:, 2] - surface[:, None]).abs() <= .006)
    supported = supported.reshape(count, choices, vertices)
    supported = (supported | ~mask[:, None]).all(-1)
    supported &= (normal[:, :1, 2] > .97) & ((hit[:, :1, 2] - surface[:, None]).abs() <= .006)
    # Sort and build all projected hulls on device. Coordinates are translated
    # in float64 before queries to preserve accuracy in distant room instances.
    xy = (world[..., :2] - anchor[:, None, None, :2]).reshape(-1, vertices, 2)
    active = mask[:, None].expand(-1, choices, -1).reshape(-1, vertices)
    xy = xy.masked_fill(~active[..., None], torch.inf)
    order = xy[..., 1].argsort(dim=-1, stable=True)
    xy = xy.gather(1, order[..., None].expand(-1, -1, 2))
    order = xy[..., 0].argsort(dim=-1, stable=True)
    xy = xy.gather(1, order[..., None].expand(-1, -1, 2)).double().contiguous()
    sizes = torch.empty(len(xy), device=world.device, dtype=torch.int32)
    hull = torch.empty((len(xy), 2*vertices, 2), device=world.device, dtype=torch.float64)
    _launch(_hulls, len(xy), [wp.from_torch(xy, dtype=wp.vec2d),
        wp.from_torch(active.sum(-1).int()), wp.from_torch(hull, dtype=wp.vec2d), wp.from_torch(sizes)], world.device)
    # Cache per shared mesh, never per environment. This topology setup has no
    # candidate-specific geometry or CPU copies of runtime state.
    edges, ids, counts, starts, maximum = _boundary_bank(geometry.geometries)
    invalid = torch.zeros(len(xy), device=world.device, dtype=torch.int32)
    if maximum:
        support = geometry._support_surface_batch
        _launch(_boundary_intrusion, (len(xy), maximum), [
            wp.from_torch(hull, dtype=wp.vec2d), wp.from_torch(sizes), choices,
            wp.from_torch(edges, dtype=wp.vec3d), wp.from_torch(ids), wp.from_torch(starts), wp.from_torch(counts),
            wp.from_torch(geometry.scene_indices), wp.from_torch(geometry.origins.double(), dtype=wp.vec3d),
            wp.from_torch(geometry.orientations.double(), dtype=wp.vec4d), wp.from_torch(anchor.contiguous(), dtype=wp.vec3d),
            wp.from_torch(identities[:, 0].contiguous()), wp.from_torch(geometry.present),
            wp.from_torch(support.mesh_ids, dtype=wp.uint64), wp.from_torch(support.face_support_ids),
            wp.from_torch(support.support_offsets), wp.from_torch(invalid)], world.device)
    return supported & (sizes.reshape(count, choices) >= 3) & ~invalid.reshape(count, choices).bool()


def placement_footprint_inside(runtime, geometry, state, rows, world, destination, surface):
    if not runtime.to_basket:
        return external_footprint_inside(geometry.select(rows), world, runtime.point_mask[rows], destination, surface)
    # Use the actual floor collider, not its axis-aligned bounding box.
    floor = runtime.basket.boxes[runtime.basket.names.index('back_box_062')]
    faces = torch.tensor([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
                          [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]],
                         device=world.device)
    root = state['root_states'][rows]
    quads = _quat_rotate(root[:, None, None, 3:7], floor[faces][None]) + root[:, None, None, :3]
    normals = torch.cross(quads[:, :, 1]-quads[:, :, 0], quads[:, :, 2]-quads[:, :, 0], dim=-1)
    upward = normals[..., 2]/normals.norm(dim=-1).clamp_min(1e-15)
    selected = upward.argmax(-1)
    polygon = quads[torch.arange(len(rows), device=world.device), selected]
    edge = polygon.roll(-1, 1)[..., :2]-polygon[..., :2]
    delta = world[..., None, :2]-polygon[:, None, None, :, :2]
    cross = edge[:, None, None, :, 0]*delta[..., 1]-edge[:, None, None, :, 1]*delta[..., 0]
    # Retain the pre-existing 6mm basket-edge inset as well as full containment.
    inside = (cross >= .006*edge.norm(dim=-1)[:, None, None]).all(-1)
    return (inside | ~runtime.point_mask[rows, None]).all(-1)
