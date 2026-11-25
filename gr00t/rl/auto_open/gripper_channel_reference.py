"""Offline planar reference for a contact channel cut out of a margin volume.

This is a geometry-development oracle, not a replacement for the deployed 3D
checks. Coordinates and margins use the caller's consistent length units.
The protected channel removes added margin only; original solids always win.
Rounded exterior corners retain their Euclidean margin.
"""
import numpy as np


def polygon_membership(points, polygon):
    """Even/odd membership; a physical boundary counts as occupied."""
    points = np.asarray(points, dtype=np.float64)
    polygon = np.asarray(polygon, dtype=np.float64)
    inside = np.zeros(points.shape[:-1], dtype=bool)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        crosses = (a[1] > points[..., 1]) != (b[1] > points[..., 1])
        if b[1] != a[1]:
            x = a[0] + (points[..., 1]-a[1])*(b[0]-a[0])/(b[1]-a[1])
            inside ^= crosses & (points[..., 0] < x)
    # Analytic line/capsule event calculations can leave a boundary point a
    # few picometres off a long channel edge. Scale this purely numerical
    # equality tolerance with the polygon extent, not with the 10 mm margin.
    boundary_tolerance = 1.e-10*max(1., float(np.ptp(polygon, axis=0).max()))
    return inside | (polygon_distance(points, polygon) <= boundary_tolerance)


def polygon_distance(points, polygon):
    """Exact point-to-boundary distance, including rounded-corner directions."""
    points = np.asarray(points, dtype=np.float64)
    polygon = np.asarray(polygon, dtype=np.float64)
    distance_sq = np.full(points.shape[:-1], np.inf)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = b-a
        denominator = np.dot(edge, edge)
        if denominator == 0:
            delta = points-a
        else:
            parameter = np.clip(np.sum((points-a)*edge, axis=-1)/denominator, 0., 1.)
            delta = points-a-parameter[..., None]*edge
        distance_sq = np.minimum(distance_sq, np.sum(delta*delta, axis=-1))
    return np.sqrt(distance_sq)


def channel_margin(points, solids, channel, margin):
    """Return original occupancy, added-margin occupancy, and solid distance.

    Set expression: S union ((S (+) ball(margin)) minus C), where S is the
    original solid union and C the explicitly authored contact channel. This
    avoids the different operation of exempting entire nearby external faces.
    It is intentionally a reference implementation with loops, for OFFLINE
    modeling and tests only; online integration must use a cached representation.
    """
    if margin < 0:
        raise ValueError('margin must be nonnegative')
    points = np.asarray(points, dtype=np.float64)
    occupied = np.zeros(points.shape[:-1], dtype=bool)
    distance = np.full(points.shape[:-1], np.inf)
    for polygon in solids:
        occupied |= polygon_membership(points, polygon)
        distance = np.minimum(distance, polygon_distance(points, polygon))
    in_channel = polygon_membership(points, channel)
    added_margin = (~occupied) & (~in_channel) & (distance < margin)
    return occupied, added_margin, distance


def segment_margin(start, end, solids, channel, margin):
    """Audit an entire planar segment by analytic boundary events.

    Polygon crossings and edge-capsule boundaries partition the segment into
    intervals of constant occupancy. This finds short violations that a dense
    but finite point sampler can miss. It certifies a segment, not the interior
    of a target polygon or a spatial trajectory between different sections.
    """
    start = np.asarray(start, dtype=np.float64)
    direction = np.asarray(end, dtype=np.float64)-start
    length_sq = np.dot(direction, direction)
    if length_sq == 0:
        solid, added, _ = channel_margin(start[None], solids, channel, margin)
        return bool(solid[0]), bool(added[0])
    events = [0., 1.]
    cross = lambda a, b: a[0]*b[1]-a[1]*b[0]
    for index, polygon in enumerate([*solids, channel]):
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            edge = b-a
            denominator = cross(direction, edge)
            if abs(denominator) > 1.e-15:
                events.append(cross(a-start, edge)/denominator)
                if index < len(solids):
                    shift = margin*np.linalg.norm(edge)/denominator
                    events.extend([events[-1]-shift, events[-1]+shift])
            if index < len(solids):
                offset = start-a
                linear = np.dot(direction, offset)
                discriminant = linear*linear-length_sq*(np.dot(offset, offset)-margin*margin)
                if discriminant >= 0:
                    root = np.sqrt(discriminant)
                    events.extend([(-linear-root)/length_sq, (-linear+root)/length_sq])
    events = np.unique(np.clip(events, 0., 1.))
    parameters = np.concatenate((events, .5*(events[:-1]+events[1:])))
    points = start+parameters[:, None]*direction
    solid, added, _ = channel_margin(points, solids, channel, margin)
    return bool(solid.any()), bool(added.any())
