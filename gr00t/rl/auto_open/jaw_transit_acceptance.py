"""Conservative material-point evidence of travel through a physical jaw.

A new inside point alone is deliberately insufficient. Track each handle
material point in each rigid jaw's local frame. A complete outside/inside/
outside episode is rejected only when its exterior endpoints cross opposite
support planes of an original convex collider AND their chord intersects that
collider's strict interior. Test episodes on the whole jaw union, so internal
convex-decomposition boundaries cannot create entry/exit events. Initial
inside episodes are inherited contacts, not evidence of a new traversal.

This is a sufficient sampled-geometry guard, not complete continuous collision
detection. It does not measure, rank, or threshold penetration depth. Red
regions retain their existing collision policy; they are not physical solids
for this additional traversal test.
"""
import torch
import warp as wp


@wp.struct
class JawPlanes:
    normals: wp.array2d(dtype=wp.vec3d)
    lower: wp.array2d(dtype=wp.float64)
    upper: wp.array2d(dtype=wp.float64)
    sizes: wp.array(dtype=wp.int32)
    bodies: wp.array(dtype=wp.int32)
    bounds_low: wp.array(dtype=wp.vec3d)
    bounds_high: wp.array(dtype=wp.vec3d)


@wp.func
def _union_state(point: wp.vec3d, body: int, planes: JawPlanes):
    # -1 definitely outside, 0 boundary, +1 inside a component. Boundary
    # observations never start/end episodes, including an exact abutting seam.
    state = int(-1)
    for part in range(planes.sizes.shape[0]):
        if planes.bodies[part] == body and state != 1:
            low = planes.bounds_low[part]
            high = planes.bounds_high[part]
            contained = (point[0] >= low[0] and point[0] <= high[0] and
                         point[1] >= low[1] and point[1] <= high[1] and
                         point[2] >= low[2] and point[2] <= high[2])
            strict = bool(True)
            face = int(0)
            while contained and face < planes.sizes[part]:
                # Strict interior excludes surface-only tangencies. All
                # comparisons use float64; there is no geometric depth margin.
                value = wp.dot(planes.normals[part, face], point)
                contained = value <= planes.upper[part, face]
                strict = strict and value < planes.upper[part, face]
                face += 1
            if contained:
                state = int(0)
                if strict:
                    state = int(1)
    return state


@wp.func
def _spans_solid(start: wp.vec3d, end: wp.vec3d, body: int, planes: JawPlanes):
    found = bool(False)
    for part in range(planes.sizes.shape[0]):
        if planes.bodies[part] == body and not found:
            span = bool(False)
            enter = wp.float64(0.)
            leave = wp.float64(1.)
            intersects = bool(True)
            for face in range(planes.sizes[part]):
                normal = planes.normals[part, face]
                low = planes.lower[part, face]
                high = planes.upper[part, face]
                a = wp.dot(normal, start)
                b = wp.dot(normal, end)
                span = span or (a >= high and b <= low) or (b >= high and a <= low)
                delta = b-a
                if delta < wp.float64(0.):
                    enter = wp.max(enter, (high-a)/delta)
                elif delta > wp.float64(0.):
                    leave = wp.min(leave, (high-a)/delta)
                elif a >= high:
                    intersects = False  # On a face is a tangent, not interior.
            found = span and intersects and enter < leave
    return found


@wp.func
def _local_point(world: wp.vec3d, position: wp.vec3d, orientation: wp.vec4d,
                 moving: wp.vec4d, pivot: wp.vec3d, body: int):
    rotation = wp.quatd(orientation[1], orientation[2], orientation[3], orientation[0])
    point = wp.quat_rotate_inv(rotation, world-position)
    if body == 1:
        mq = wp.quatd(moving[1], moving[2], moving[3], moving[0])
        point = wp.quat_rotate_inv(mq, point-pivot)
    return point


@wp.kernel
def _transits(points: wp.array2d(dtype=wp.vec3d), mask: wp.array2d(dtype=wp.bool),
              p: wp.array2d(dtype=wp.vec3d), q: wp.array2d(dtype=wp.vec4d),
              moving: wp.array2d(dtype=wp.vec4d), length: wp.array(dtype=wp.int64),
              pivot: wp.vec3d, planes: JawPlanes, counts: wp.array2d(dtype=wp.int64)):
    row, sample, body = wp.tid()
    if mask[row, sample] and length[row] > 1:
        world = points[row, sample]
        previous = _local_point(world, p[row, 0], q[row, 0], moving[row, 0], pivot, body)
        initial_state = _union_state(previous, body, planes)
        was_inside = initial_state > 0
        outside_seen = initial_state < 0
        entered = bool(False)
        entry = wp.vec3d(wp.float64(0.))
        found = bool(False)
        tick = int(1)
        while tick < length[row] and not found:
            point = _local_point(world, p[row, tick], q[row, tick], moving[row, tick], pivot, body)
            state = _union_state(point, body, planes)
            if state > 0:
                if not was_inside and outside_seen:
                    entry = previous
                    entered = True
                was_inside = True
                outside_seen = False
            elif state < 0:
                if was_inside and entered:
                    found = _spans_solid(entry, point, body, planes)
                entered = False
                was_inside = False
                outside_seen = True
                previous = point
            tick += 1
        if found:
            wp.atomic_add(counts, row, body, wp.int64(1))


class JawTransitGeometry:
    """Immutable support planes prepared once, outside the search clock."""
    def __init__(self, fixed_parts, moving_parts):
        import numpy as np
        from scipy.spatial import ConvexHull
        wp.init()
        device = fixed_parts[0].device
        records = []
        for body, parts in enumerate((fixed_parts, moving_parts)):
            for source in parts:
                vertices = source.detach().double().cpu().numpy().reshape(-1, 3)
                # Hull equations supply consistent outward normals regardless
                # of the authored triangle winding. Exact duplicate equations
                # are removed without rounding geometry or replacing a part.
                equations = np.unique(ConvexHull(vertices).equations, axis=0)
                normals = equations[:, :3]
                projection = vertices @ normals.T
                records.append((body, normals, projection.min(0), projection.max(0),
                                vertices.min(0), vertices.max(0)))
        width = max(len(r[1]) for r in records)
        normals = np.zeros((len(records), width, 3))
        lower = np.zeros((len(records), width))
        upper = lower.copy()
        for index, record in enumerate(records):
            count = len(record[1])
            normals[index, :count], lower[index, :count], upper[index, :count] = record[1:4]
        values = (normals, lower, upper,
                  np.array([len(r[1]) for r in records], dtype=np.int32),
                  np.array([r[0] for r in records], dtype=np.int32),
                  np.stack([r[4] for r in records]), np.stack([r[5] for r in records]))
        self.storage = tuple(torch.as_tensor(v, device=device).contiguous() for v in values)
        self.planes = JawPlanes()
        (self.planes.normals, self.planes.lower, self.planes.upper,
         self.planes.sizes, self.planes.bodies, self.planes.bounds_low,
         self.planes.bounds_high) = (
             wp.from_torch(v, dtype=wp.vec3d if i in (0, 5, 6) else None)
             for i, v in enumerate(self.storage))
        wp.load_module(module=__name__, device=str(device))

    @torch.no_grad()
    def counts(self, world_points, mask, p, q, moving, length, pivot):
        """Count distinct material-point witnesses for fixed and moving jaws.

        Published samples are checked. Callers may supply a denser command
        interpolation for additional coverage; no outside/outside chord alone
        is used to reject a trajectory, since rotations can curve around jaws.
        """
        result = torch.zeros((len(p), 2), device=p.device, dtype=torch.long)
        if p.shape[1] < 2:
            return result
        vectors = [v.double().contiguous() for v in (world_points, p, q, moving)]
        wp.launch(_transits, dim=(len(p), world_points.shape[1], 2), inputs=[
            wp.from_torch(vectors[0], dtype=wp.vec3d), wp.from_torch(mask.contiguous()),
            wp.from_torch(vectors[1], dtype=wp.vec3d), wp.from_torch(vectors[2], dtype=wp.vec4d),
            wp.from_torch(vectors[3], dtype=wp.vec4d), wp.from_torch(length.long().contiguous()),
            wp.vec3d(*pivot), self.planes, wp.from_torch(result)], device=str(p.device))
        return result


@torch.no_grad()
def jaw_transit_counts(model, lever, rows, p, q, a, length):
    """Use current handle material points and the original physical jaw union."""
    from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
    world = lever.pose[rows, None, :3] + rotate(lever.pose[rows, None, 3:7], lever.points[rows])
    return model.jaw_transit_geometry.counts(world, lever.mask[rows], p, q,
        model.moving_pose(a), length, model.jaw_transit_pivot)
