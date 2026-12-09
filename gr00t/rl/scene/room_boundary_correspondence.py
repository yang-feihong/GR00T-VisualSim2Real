"""Map simplified architectural anchors to the authored room boundary.

Simplification groups wall runs; it must not move the endpoint of a room-side
visibility test outside the original room. Recover a contiguous native path,
without enlarging the room or relaxing paths across holes/other rooms.
"""
import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import substring


def _forward_path(ring, start, end):
    if start == end:
        return None
    if end > start:
        path = substring(ring, start, end)
    else:
        first = substring(ring, start, ring.length)
        last = substring(ring, 0., end)
        path = LineString(list(first.coords)+list(last.coords)[1:])
    return path if path.geom_type == 'LineString' and path.length else None


def native_room_boundary_path(room, segment, maximum_deviation_m):
    """Return the corresponding native exterior run, or None if ambiguous.

    The deviation bound is the generator's existing simplification tolerance,
    not added sampling clearance. Never substitute a room buffer or a chord
    for its actual boundary. Returned endpoints preserve segment direction.
    """
    if room.is_empty or segment.is_empty or segment.geom_type != 'LineString':
        return None
    if maximum_deviation_m < 0:
        raise ValueError('Boundary simplification tolerance must be nonnegative')
    polygons = [room] if room.geom_type == 'Polygon' else list(room.geoms)
    ends = np.asarray(segment.coords)[[0,-1]]
    candidates = []
    for polygon in polygons:
        if polygon.geom_type != 'Polygon':
            continue
        ring = LineString(polygon.exterior.coords)
        a, b = [ring.project(Point(p)) for p in ends]
        forward = _forward_path(ring, a, b)
        backward = _forward_path(ring, b, a)
        paths = [forward, LineString(list(backward.coords)[::-1]) if backward is not None else None]
        for path in paths:
            if path is None:
                continue
            deviation = float(shapely.hausdorff_distance(segment, path))
            if deviation <= maximum_deviation_m+1e-9:
                candidates.append((deviation,path.length,path))
    if not candidates:
        return None
    return min(candidates,key=lambda row:row[:2])[2]
