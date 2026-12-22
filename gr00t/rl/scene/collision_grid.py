"""Shared scene collision projection and immutable occupancy grids."""
from gr00t.rl.startup_timing import startup_phase, get_startup_timing

from pathlib import Path

import numpy as np


def mesh_triangles(prim, cache, *, relative_to=None):
    from pxr import UsdGeom
    if prim.IsA(UsdGeom.Cube):
        from gr00t.rl.simulator.isaacsim.collision_mesh import indexed_world_mesh, indexed_relative_mesh
        points, faces = (indexed_world_mesh(prim, cache) if relative_to is None
                         else indexed_relative_mesh(prim, cache, relative_to))
        return points[faces]
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    if not len(points):
        return np.empty((0, 3, 3))
    if relative_to is None:
        xf = np.asarray(cache.GetLocalToWorldTransform(prim))
    else:
        from gr00t.rl.simulator.isaacsim.collision_mesh import relative_transform
        xf = np.asarray(relative_transform(prim, cache, relative_to))
    points = points @ xf[:3, :3] + xf[3, :3]
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
    if not len(counts):
        return np.empty((0, 3, 3))
    if np.all(counts == 3):
        return points[indices.reshape(-1, 3)]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    faces = []
    for j in range(1, int(counts.max()) - 1):
        s = starts[counts > j + 1]
        faces.append(np.stack([indices[s], indices[s + j], indices[s + j + 1]], 1))
    return points[np.concatenate(faces)] if faces else np.empty((0, 3, 3))


def oriented_mesh_triangles(prim, cache, *, relative_to=None):
    """Collision query triangles with effective USD/frame handedness applied."""
    from gr00t.rl.simulator.isaacsim.collision_mesh import oriented_faces, relative_transform
    triangles = mesh_triangles(prim, cache, relative_to=relative_to)
    transform = (cache.GetLocalToWorldTransform(prim) if relative_to is None
                 else relative_transform(prim, cache, relative_to))
    order = oriented_faces(prim, transform, np.array([[0, 1, 2]], dtype=np.int32))[0]
    return triangles[:, order]


def clip_height(poly, counts, z, above):
    out = np.zeros((len(poly), 6, 3))
    lengths = np.zeros(len(poly), dtype=int)
    rows = np.arange(len(poly))
    for j in range(poly.shape[1]):
        valid = j < counts
        a = poly[rows, (j - 1) % np.maximum(counts, 1)]
        b = poly[:, j]
        inside_a = a[:, 2] >= z if above else a[:, 2] <= z
        inside_b = b[:, 2] >= z if above else b[:, 2] <= z
        cross = valid & (inside_a != inside_b)
        r = rows[cross]
        t = (z - a[cross, 2]) / (b[cross, 2] - a[cross, 2])
        out[r, lengths[r]] = a[cross] + t[:, None] * (b[cross] - a[cross])
        lengths[r] += 1
        r = rows[valid & inside_b]
        out[r, lengths[r]] = b[r]
        lengths[r] += 1
    return out, lengths


class CollisionGrid:
    """Source collision projection; outside the finite map is always blocked."""
    def __init__(self, lower, upper, resolution=0.02, occupied=None):
        self.lower = np.asarray(lower, dtype=float)
        self.resolution = float(resolution)
        size = np.ceil((np.asarray(upper) - self.lower) / resolution).astype(int) + 1
        self.occupied = np.zeros((size[1], size[0]), np.uint8) if occupied is None else occupied

    def pixels(self, xy):
        return np.rint((np.asarray(xy) - self.lower) / self.resolution).astype(np.int32)

    def paint(self, triangles, lower_z=0.08, upper_z=1.60, canvas=None):
        import cv2
        canvas = self.occupied if canvas is None else canvas
        select = (triangles[:, :, 2].max(1) >= lower_z) & (triangles[:, :, 2].min(1) <= upper_z)
        t = triangles[select]
        if not len(t):
            return
        # Bound temporary clipping arrays for detailed room meshes. Chunking
        # preserves polygon order and the exact same OpenCV occupancy pixels.
        for offset in range(0, len(t), 32768):
            chunk = t[offset:offset + 32768]
            p, c = clip_height(chunk, np.full(len(chunk), 3), lower_z, True)
            p, c = clip_height(p, c, upper_z, False)
            pixels = self.pixels(p[:, :, :2])
            valid = c >= 3
            # A convex integer polygon confined to a 2x2 pixel block fills
            # exactly its vertex pixels: every edge has length <=1 per axis,
            # leaving no additional interior lattice point. Batch these dense
            # CAD projections instead of issuing millions of OpenCV calls.
            vertices = np.arange(pixels.shape[1])[None] < c[:, None]
            bounded = np.where(vertices[:, :, None], pixels, pixels[:, :1])
            small = ((bounded.max(1) - bounded.min(1)) <= 1).all(-1) & valid
            points = pixels[small][vertices[small]]
            inside = ((points >= 0).all(-1) & (points[:, 0] < canvas.shape[1])
                      & (points[:, 1] < canvas.shape[0]))
            points = points[inside]
            canvas[points[:, 1], points[:, 0]] = 1
            remaining = valid & ~small
            for polygon, count in zip(pixels[remaining], c[remaining]):
                cv2.fillConvexPoly(canvas, polygon[:count], 1)

    def blocked(self, polygon, occupied=None):
        import cv2
        p = self.pixels(polygon)
        low, high = p.min(0), p.max(0)
        canvas = self.occupied if occupied is None else occupied
        if np.any(low < 0) or high[0] >= canvas.shape[1] or high[1] >= canvas.shape[0]:
            return True
        roi = canvas[low[1]:high[1] + 1, low[0]:high[0] + 1]
        mask = np.zeros(roi.shape, np.uint8)
        cv2.fillConvexPoly(mask, p - low, 1)
        return bool(np.any(roi & mask))

    def line_free(self, start, end, radius=0.36, occupied=None):
        delta = np.asarray(end) - start
        length = np.linalg.norm(delta)
        if length < 1e-6:
            tangent = np.array([0., 1.])
        else:
            tangent = np.array([-delta[1], delta[0]]) / length
        along = np.array([tangent[1], -tangent[0]]) * radius
        # Rectangle includes end caps; conservative versus a circular footprint.
        corners = [start - along + radius*tangent, start - along - radius*tangent,
                   end + along - radius*tangent, end + along + radius*tangent]
        return not self.blocked(corners, occupied)

    def save(self, path):
        import os,tempfile
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        temporary=None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as stream:
                temporary=Path(stream.name)
                np.savez_compressed(stream,lower=self.lower,resolution=self.resolution,occupied=self.occupied)
            os.replace(temporary,path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            lower, res, occ = data['lower'], float(data['resolution']), data['occupied']
        return cls(lower, lower + np.array(occ.shape[::-1])*res, res, occ)


def above_ground_surface_mask(triangles, ceiling):
    """Keep obstacle faces that extend above the admitted ground plane.

    A low vertical skirt is part of the same traversable ground as its top;
    face orientation, asset labels and absolute world Z do not change that.
    Crossing/raised surfaces remain obstacles. This does not sample footsteps.
    """
    return ~(np.asarray(triangles)[..., 2] <= ceiling).all(-1)


def above_ground_indexed_faces(points, faces, ceiling):
    """Shared bounded-memory extraction for every indexed static scene mesh."""
    keep = np.ones(len(faces), dtype=bool)
    for start in range(0, len(faces), 32768):
        keep[start:start+32768] = above_ground_surface_mask(points[faces[start:start+32768]], ceiling)
    return keep


def obstacle_mesh_triangles(prim, cache, ground_z, *, relative_to=None):
    """Surfaces in the requested frame, filtered by the world ground plane."""
    triangles = mesh_triangles(prim, cache, relative_to=relative_to)
    world = triangles
    if relative_to is not None:
        matrix = np.asarray(cache.GetLocalToWorldTransform(relative_to))
        world = triangles @ matrix[:3, :3] + matrix[3, :3]
    return triangles[above_ground_surface_mask(world, ground_z + .002)]


@startup_phase('geometry.read_collision_surfaces')
def read_collision_surfaces(usd_path, *, excluded_prims=(), ground_z=0., include_support=False):
    """Read enabled source surfaces, with explicit scene-relative exclusions."""
    from pxr import Usd, UsdGeom
    from gr00t.rl.simulator.isaacsim.collision_mesh import enabled_collision_meshes
    from gr00t.rl.simulator.isaacsim.scene_semantics import is_walkable_ground_path

    with get_startup_timing().phase('geometry.open_collision_usd',asset=str(usd_path)):
        stage = Usd.Stage.Open(str(usd_path))
    stage.SetEditTarget(stage.GetSessionLayer())
    for path in excluded_prims:
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError('Missing excluded scene component: ' + path)
        prim.SetActive(False)
    transforms = UsdGeom.XformCache()
    obstacles, supports = [], []
    for prim in enabled_collision_meshes(stage, include_cubes=True):
        walkable = is_walkable_ground_path(str(prim.GetPath()))
        if walkable and not include_support:
            continue
        part = mesh_triangles(prim, transforms)
        if not len(part):
            continue
        normal = np.cross(part[:, 1] - part[:, 0], part[:, 2] - part[:, 0])
        if include_support:
            length = np.linalg.norm(normal, axis=-1)
            supported_slope = (length > 1e-12) & (np.abs(normal[:, 2]) >= .97 * length)
            near_floor = ((part[:, :, 2].min(-1) <= ground_z + .05) &
                          (part[:, :, 2].max(-1) >= ground_z - .05))
            supports.append(part[supported_slope & near_floor])
        if walkable:
            continue
        obstacles.append(part[above_ground_surface_mask(part, ground_z + .002)])
    def combined(parts):
        return np.concatenate(parts).astype(np.float32) if parts else np.empty((0, 3, 3), np.float32)
    if not include_support:
        return combined(obstacles)
    dependencies = []
    for layer in stage.GetUsedLayers():
        if layer.realPath and Path(layer.realPath).is_file():
            path = Path(layer.realPath)
            info = path.stat()
            dependencies.append((str(path), info.st_mtime_ns, info.st_size))
    return combined(obstacles), combined(supports), dependencies


@startup_phase('geometry.triangle_cache')
def collision_triangles(usd_path, *, excluded_prims=(), ground_z=0., cache=True):
    """Shared immutable scene-variant cache; callers only supply exclusions."""
    import fcntl
    import hashlib
    import os
    import tempfile
    from gr00t.rl.apps.runtime_cache import derived_cache_directory

    source = Path(usd_path).resolve()
    if not cache:
        return read_collision_surfaces(source, excluded_prims=excluded_prims, ground_z=ground_z)
    identity = repr((str(source), source.stat().st_mtime_ns, tuple(sorted(excluded_prims)),
                     ground_z, 'scene-collision-triangles-v2-ground-plane'))
    root = derived_cache_directory('scene_collision_triangles')
    path = root / (hashlib.sha256(identity.encode()).hexdigest() + '.npz')
    with path.with_suffix('.lock').open('a') as lock:
        with get_startup_timing().phase('geometry.triangle_cache_lock',path=str(path)):
            fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            timing=get_startup_timing()
            if timing.active:timing.mark('triangle_cache',outcome='disk_hit',path=str(path),bytes=path.stat().st_size)
            with get_startup_timing().phase('geometry.triangle_cache_read',path=str(path)):
                with np.load(path, allow_pickle=False) as data:
                    return data['triangles']
        get_startup_timing().mark('triangle_cache',outcome='build',path=str(path))
        values = read_collision_surfaces(source, excluded_prims=excluded_prims, ground_z=ground_z)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=root, suffix='.npz', delete=False) as output:
                temporary = Path(output.name)
                with get_startup_timing().phase('geometry.triangle_cache_write',triangles=len(values),path=str(path)):
                    np.savez_compressed(output, triangles=values)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return values


@startup_phase('occupancy.project_grid')
def project_collision_grid(triangles, *, resolution=.02, ground_z=0.,
                           domain=None, fallback_bounds=None):
    """One height-clipped projection for every task; no robot or task policy."""
    points = triangles if domain is None else domain
    if not len(points):
        raise ValueError('Scene has no collision surfaces defining map bounds')
    xy = points[:, :, :2].reshape(-1, 2)
    lower, upper = xy.min(0) - .5, xy.max(0) + .5
    def cells():
        return np.prod(np.ceil((np.asarray(upper) - lower) / resolution) + 1)
    if cells() > 16000000:
        if fallback_bounds is None:
            raise ValueError('Scene collision grid exceeds safe cell limit')
        lower, upper = fallback_bounds() if callable(fallback_bounds) else fallback_bounds
        if cells() > 16000000:
            raise ValueError('Architectural collision grid still exceeds safe cell limit')
    grid = CollisionGrid(lower, upper, resolution)
    grid.paint(triangles, lower_z=ground_z + .015, upper_z=ground_z + 1.60)
    return grid

