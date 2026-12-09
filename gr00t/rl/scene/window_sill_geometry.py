"""Offline window-body evidence, independent of support asset names.

Horizontal shelves are deliberately excluded when measuring the vertical body:
otherwise a real sill authored inside the window asset would exclude itself.
"""
import numpy as np
import shapely
from shapely.geometry import shape, mapping

WINDOW_CLASSES = ('window', 'windowsill', 'window_sill')
WINDOW_SILL_VERSION = 'room_interior_window_sill_v2'


def window_body(entity, triangles):
    """Measure the vertical window body, not the complete asset bounding box."""
    footprint = shape(entity['footprint'])
    rectangle = footprint.minimum_rotated_rectangle
    if rectangle.geom_type != 'Polygon' or not len(triangles):
        return None
    corners = np.asarray(rectangle.exterior.coords)[:4]
    edges = np.roll(corners, -1, axis=0) - corners
    axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])
    t = np.asarray(triangles, dtype=float)
    cross = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(lengths[:, None], 1e-20)
    height = float(t[:, :, 2].max()-t[:, :, 2].min())
    # Broad, upright faces spanning a substantial fraction of the window height
    # establish its body. Bottom rails and horizontal trim cannot establish it.
    all_upright = ((np.abs(normals[:, 2]) < .1)
                   & (np.ptp(t[:, :, 2], axis=1) >= max(.15, .2*height)))
    upright = all_upright & (np.abs(normals[:, :2] @ normal) > .9)
    if not upright.any():
        return None
    # A bay window can have tall trim at its inner opening, far in front of
    # the glazing. Measuring all those depths as one solid body would erase
    # the real sill between that trim and the glazing. Use the principal
    # group of parallel upright surfaces, weighted by actual triangle area.
    faces = t[upright]
    centers = faces[:, :, :2].mean(1) @ normal
    order = np.argsort(centers)
    groups = np.split(order, np.flatnonzero(np.diff(centers[order]) > .12)+1)
    area = lengths[upright]/2
    principal = max(groups, key=lambda group: area[group].sum())
    vertices = faces[principal].reshape(-1, 3)
    along, depth = vertices[:, :2] @ axis, vertices[:, :2] @ normal
    # Bay windows have perpendicular side panes as well as a front pane.
    # Their rails must not become little extra "sills" beside the main one.
    exclusions = shapely.convex_hull(shapely.multipoints(t[all_upright, :, :2]))
    exclusion = shapely.union_all(exclusions)
    # Deep bay windows also bound their sill with left/right side panes.
    # Points outside those panes are on the exterior side of the bay even
    # though they are on the room side of its front pane.
    inner_min, inner_max = float(along.min()), float(along.max())
    lateral = all_upright & (np.abs(normals[:, :2] @ axis) > .9)
    lateral &= np.ptp(t[:, :, :2] @ normal, axis=1) >= .15
    if lateral.any():
        sides = t[lateral]
        centers = sides[:, :, :2].mean(1) @ axis
        order = np.argsort(centers)
        groups = np.split(order, np.flatnonzero(np.diff(centers[order]) > .12)+1)
        midpoint = (inner_min+inner_max)/2
        for group in groups:
            projected = sides[group, :, :2] @ axis
            if centers[group].mean() < midpoint:
                inner_min = max(inner_min, float(projected.max()))
            else:
                inner_max = min(inner_max, float(projected.min()))
    return dict(axis=axis.tolist(), normal=normal.tolist(),
                along_min_m=float(along.min()), along_max_m=float(along.max()),
                interior_along_min_m=inner_min, interior_along_max_m=inner_max,
                depth_min_m=float(depth.min()), depth_max_m=float(depth.max()),
                body_bottom_m=float(vertices[:, 2].min()),
                body_top_m=float(vertices[:, 2].max()),
                evidence_triangles=len(principal),
                room_connection_extra_m=float(np.ptp(t[:, :, :2].reshape(-1,2) @ normal)),
                vertical_surface_groups=len(groups),
                upright_exclusion_geometry=mapping(exclusion),
                definition='principal parallel group of tall upright collision faces by area; excludes shelves, short rails and detached inner opening trim')


def read_window_bodies(source, entities):
    windows = [e for e in entities if e['raw_class'] == 'window']
    if not windows:
        return {}
    from pxr import Usd, UsdGeom, UsdPhysics
    from gr00t.rl.scene.collision_grid import mesh_triangles
    stage = Usd.Stage.Open(str(source))
    cache = UsdGeom.XformCache()
    result = {}
    for entity in windows:
        triangles = []
        # Source mesh lists identify the instance even when collision shapes
        # have been replaced by simplified children.
        paths = set()
        for path in entity['source_primitives']:
            root = stage.GetPrimAtPath(path)
            if not root:
                continue
            for prim in Usd.PrimRange(root):
                if str(prim.GetPath()) in paths or not prim.IsA(UsdGeom.Mesh):
                    continue
                paths.add(str(prim.GetPath()))
                if (prim.HasAPI(UsdPhysics.CollisionAPI)
                        and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()):
                    triangles.append(mesh_triangles(prim, cache))
        body = window_body(entity, np.concatenate(triangles) if triangles else [])
        if body is not None:
            result[entity['id']] = body
    return result


def room_side(body, room, reach):
    """Return the locally evidenced room side; a nearby room is insufficient."""
    axis, normal = np.asarray(body['axis']), np.asarray(body['normal'])
    middle = (body['depth_min_m']+body['depth_max_m'])/2
    def strip(lo, hi):
        from shapely.geometry import Polygon
        return Polygon([axis*a+normal*b for a,b in
            [(body['along_min_m'],lo),(body['along_max_m'],lo),
             (body['along_max_m'],hi),(body['along_min_m'],hi)]])
    positive = room.intersection(strip(middle, body['depth_max_m']+reach)).area
    negative = room.intersection(strip(body['depth_min_m']-reach, middle)).area
    if max(positive, negative) <= 1e-6 or min(positive, negative) > .1*max(positive, negative):
        return 0
    return 1 if positive > negative else -1


def interior_sill_points(body, room, x, y, z, *, support_width, room_reach,
                         height_tolerance):
    """Qualified centers outside the frame, on this room's side of the opening.

    The existing support probe must fit outside the vertical body. Room-floor
    polygons need not include the wall thickness: a normal segment may connect
    the platform into the room, but cannot go through the window to its back.
    """
    room_reach += body.get('room_connection_extra_m', 0.)
    sign = room_side(body, room, room_reach)
    if not sign:
        return np.zeros(len(x), bool), 0
    axis, normal = np.asarray(body['axis']), np.asarray(body['normal'])
    xy = np.column_stack((x, y)); along, depth = xy @ axis, xy @ normal
    edge = body['depth_max_m'] if sign > 0 else body['depth_min_m']
    # The original 9x9 support probe is a world-axis-aligned square. Its
    # projection onto a rotated window normal is not a fixed half-width.
    half = support_width/2
    normal_margin = half*np.abs(normal).sum()
    along_margin = half*np.abs(axis).sum()
    keep = ((sign*(depth-edge) >= normal_margin-1e-8)
            & (along >= body.get('interior_along_min_m', body['along_min_m'])+along_margin)
            & (along <= body.get('interior_along_max_m', body['along_max_m'])-along_margin)
            & (np.abs(z-body['body_bottom_m']) <= height_tolerance)
            & (z > .12))
    if 'upright_exclusion_geometry' in body:
        frames = shape(body['upright_exclusion_geometry'])
        shapely.prepare(frames)
        probes = shapely.box(x-half, y-half, x+half, y+half)
        keep &= ~shapely.intersects(frames, probes)
    # Local room evidence at the same position along the opening, rather than
    # a global centroid that can point the wrong way in a concave room.
    near_room = np.zeros(len(x), bool)
    for distance in np.linspace(0, room_reach, 9):
        probe = xy + sign*normal*distance
        near_room |= shapely.intersects_xy(room, probe[:, 0], probe[:, 1])
    return keep & near_room, sign
