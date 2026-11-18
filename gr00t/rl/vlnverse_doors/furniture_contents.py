"""Expand episode-local furniture removals to supported contents; never edit USD."""
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from gr00t.rl.simulator.isaacsim.collision_mesh import enabled_collision_meshes, indexed_world_mesh


def _supported(bottom, triangles):
    """At least half the bottom samples must meet a near-horizontal support face."""
    if not len(bottom) or not len(triangles):
        return False
    low, high = bottom.min(0) - [1e-6, 1e-6, .03], bottom.max(0) + [1e-6, 1e-6, .03]
    triangles = triangles[((triangles.max(1) >= low) & (triangles.min(1) <= high)).all(-1)]
    if not len(triangles):
        return False
    a = triangles[:, 0]
    u, v = triangles[:, 1] - a, triangles[:, 2] - a
    determinant = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    live = (abs(determinant) > 1e-12) & (
        abs(determinant) >= .5 * np.linalg.norm(np.cross(u, v), axis=1))
    a, u, v, determinant = a[live], u[live], v[live], determinant[live]
    matches = 0
    for point in bottom:
        delta = point[:2] - a[:, :2]
        b = (delta[:, 0] * v[:, 1] - delta[:, 1] * v[:, 0]) / determinant
        c = (u[:, 0] * delta[:, 1] - u[:, 1] * delta[:, 0]) / determinant
        height = a[:, 2] + b * u[:, 2] + c * v[:, 2]
        matches += bool(((b >= -1e-6) & (c >= -1e-6) & (b + c <= 1 + 1e-6)
                         & (abs(point[2] - height) <= .03)).any())
    return matches * 2 >= len(bottom)


def _architecture(path):
    parts = path.lower().split('/')
    return any(re.fullmatch(r'(wall|walls|floor|ceiling|door|window|column|pillar|beam|stairs)(?:_\d+)?', part)
               for part in parts[3:])


@lru_cache(maxsize=256)
def _expand(source, modified_ns, initial):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(source)
    root = stage.GetPrimAtPath('/Root/Meshes')
    if not root:
        raise ValueError('Furniture cleanup requires /Root/Meshes: ' + source)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
    transforms = UsdGeom.XformCache()
    objects = {}
    for room in root.GetChildren():
        for prim in room.GetChildren():
            path = str(prim.GetPath())
            if _architecture(path):
                continue
            box = bounds.ComputeWorldBound(prim).ComputeAlignedBox()
            low, high = np.array(box.GetMin()), np.array(box.GetMax())
            if np.isfinite(low).all() and np.isfinite(high).all() and (high > low).all():
                objects[path] = (prim, low, high)
    missing = set(initial) - set(objects)
    if missing:
        raise ValueError('Furniture removal object missing or protected: ' + ', '.join(sorted(missing)))
    geometry = {}

    def triangles(path):
        if path not in geometry:
            prim = objects[path][0]
            meshes = list(enabled_collision_meshes(stage, root=prim))
            # Purely visual contents must disappear with their support as well.
            if not meshes:
                meshes = [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
                          if p.IsA(UsdGeom.Mesh)]
            arrays = []
            for mesh in meshes:
                vertices, faces = indexed_world_mesh(mesh, transforms)
                if len(faces):
                    arrays.append(vertices[faces])
            geometry[path] = np.concatenate(arrays) if arrays else np.empty((0, 3, 3))
        return geometry[path]

    removed, pending = set(initial), list(initial)
    while pending:
        support = pending.pop()
        _, low, high = objects[support]
        for path, (_, item_low, item_high) in objects.items():
            if path in removed or item_low[2] < low[2] + .05 or item_low[2] > high[2] + .03:
                continue
            if (np.minimum(high[:2], item_high[:2]) <= np.maximum(low[:2], item_low[:2])).any():
                continue
            if np.prod(item_high[:2] - item_low[:2]) > 1.5 * np.prod(high[:2] - low[:2]):
                continue
            points = triangles(path).reshape(-1, 3)
            if not len(points):
                continue
            bottom = np.unique(np.round(points[points[:, 2] <= points[:, 2].min() + .005], 7), axis=0)
            if len(bottom) > 32:
                bottom = bottom[np.linspace(0, len(bottom) - 1, 32).astype(int)]
            if _supported(bottom, triangles(support)):
                removed.add(path)
                pending.append(path)
    return tuple(sorted(removed))


def expand_furniture_removals(source, paths):
    source = Path(source).resolve()
    return _expand(str(source), source.stat().st_mtime_ns, tuple(sorted(set(paths))))
