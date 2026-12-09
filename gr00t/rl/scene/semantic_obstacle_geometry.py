"""Actual height-clipped collider projections for offline support semantics.

An asset's global min/max Z only establishes that *some* part meets a band. It
does not make the entire authored XY silhouette an obstacle in that band.
"""
import numpy as np
import shapely
from shapely.geometry import shape, mapping

OBSTACLE_GEOMETRY_VERSION = 'height_clipped_colliders_v1'


def project_height_band(triangles, lower=.12, upper=1.05):
    from gr00t.rl.scene.collision_grid import clip_height
    parts = []
    for start in range(0, len(triangles), 8192):
        p = triangles[start:start+8192]
        overlap = (p[:, :, 2].min(1) <= upper) & (p[:, :, 2].max(1) >= lower)
        p = p[overlap]
        if not len(p):
            continue
        p, count = clip_height(p, np.full(len(p), 3), lower, True)
        p, count = clip_height(p, count, upper, False)
        p, count = p[count >= 3], count[count >= 3]
        if not len(p):
            continue
        # Repeated real vertices, never zero padding, preserve clipped hulls.
        for i in range(p.shape[1]):
            p[:, i] = np.where((i < count)[:, None], p[:, i], p[:, 0])
        geometry = shapely.convex_hull(shapely.multipoints(p[:, :, :2]))
        parts.append(shapely.union_all(shapely.set_precision(geometry, 1e-6)))
    return shapely.union_all(parts)


def read_obstacle_footprints(source, entities, lower=.12, upper=1.05):
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.scene.collision_grid import mesh_triangles
    stage = Usd.Stage.Open(str(source))
    cache = UsdGeom.XformCache()
    footprints, evidence = {}, []
    for entity in entities:
        if (entity['raw_class'] == 'floor' or entity['min_xyz'][2] >= upper
                or entity['max_xyz'][2] <= lower):
            continue
        triangles, visited, missing = [], set(), []
        for path in entity['source_primitives']:
            root = stage.GetPrimAtPath(path)
            if not root:
                missing.append(path)
                continue
            for prim in Usd.PrimRange(root):
                ident = str(prim.GetPath())
                if ident in visited or not prim.IsA(UsdGeom.Mesh):
                    continue
                visited.add(ident)
                if (prim.HasAPI(UsdPhysics.CollisionAPI)
                        and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
                    triangles.append(mesh_triangles(prim, cache))
        if missing:
            raise ValueError(f'Missing source geometry for {entity["id"]}: {missing[:3]}')
        t = np.concatenate(triangles) if triangles else np.empty((0, 3, 3))
        geometry = project_height_band(t, lower, upper)
        footprints[entity['id']] = geometry
        evidence.append(dict(asset=entity['id'], collider_triangles=len(t),
            authored_projection_area_m2=shape(entity['footprint']).area,
            band_projection_area_m2=geometry.area))
    return footprints, dict(version=OBSTACLE_GEOMETRY_VERSION,
        height_band_m=[lower, upper], assets=evidence,
        footprints={key:mapping(value) for key,value in footprints.items()})


def door_assembly(door, entities, footprints):
    """One door includes its panel and fittings, not just its source frame."""
    frame = door.get('runtime_frame_root', '')
    root = frame.rsplit('/source_frame', 1)[0] if '/source_frame' in frame else None
    members = {door['source_asset']}
    if root:
        members.update(e['id'] for e in entities if e['id'].startswith(root+'/'))
    target = shapely.union_all([shape(door['footprint'])] +
                              [footprints[key] for key in members if key in footprints])
    return target, members
