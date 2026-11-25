"""Offline construction and audit of a spatial, laterally open contact channel.

The channel is the intersection of two extruded polygons, each attached to its
jaw body. This first 3D reference deliberately does not alter production gates.
In particular, a centre-section extrusion still needs a full-width CAD audit.
"""
import numpy as np
from scipy.spatial import cKDTree
from gr00t.rl.auto_open.gripper_channel_reference import polygon_membership


def inner_section_segments(triangles, lateral=13.e-6):
    """Intersect an inner surface with a real XZ section (metres)."""
    triangles = np.asarray(triangles, dtype=np.float64)
    found = {}
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = triangles[:, i], triangles[:, j]
        denominator = b[:, 1]-a[:, 1]
        hit = (np.abs(denominator)>1.e-14) & ((a[:, 1]-lateral)*(b[:, 1]-lateral)<0)
        points = a[hit]+(b[hit]-a[hit])*((lateral-a[hit, 1])/denominator[hit])[:, None]
        for index, point in zip(np.flatnonzero(hit), points):
            found.setdefault(index, []).append(point[[0, 2]])
    return np.asarray([points for points in found.values() if len(points)==2]).reshape(-1, 2, 2)


def jaw_channel_polygon(inner_triangles, *, upper, lateral=13.e-6, join_tolerance=1.e-5):
    """Follow the actual pad/back contour and close its free side far away.

    Small endpoint joins only assemble a section graph. This does not relabel
    surfaces or modify physical solids. Ambiguous branched contours fail.
    Returned contour runs from the rear of the functional pad to its tip.
    """
    lines = inner_section_segments(inner_triangles, lateral)
    if not len(lines):
        raise ValueError('No inner surface crosses the requested section')
    points = lines.reshape(-1, 2)
    parents = np.arange(len(points))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for a, b in cKDTree(points).query_pairs(join_tolerance):
        parents[root(a)] = root(b)
    roots = np.array([root(i) for i in range(len(points))])
    vertices = {i: points[roots==i].mean(0) for i in np.unique(roots)}
    graph = {i: set() for i in vertices}
    for a, b in roots.reshape(-1, 2):
        if a != b:
            graph[a].add(b); graph[b].add(a)
    tip = max((i for i in graph if len(graph[i])==1), key=lambda i: vertices[i][0])
    ordered = [tip]
    previous = None
    while True:
        current = ordered[-1]
        if len(graph[current]) > 2:
            raise ValueError('Branched inner contour needs explicit CAD review')
        following = graph[current]-({previous} if previous is not None else set())
        if not following:
            break
        node = next(iter(following))
        if node in ordered:
            raise ValueError('Inner contour contains a cycle')
        previous = current
        ordered.append(node)
    contour = np.array([vertices[i] for i in ordered[::-1]])
    if np.ptp(contour[:, 0]) < .02:
        raise ValueError('Functional inner contour is too short')
    far_x = max(.3, float(contour[:, 0].max()+.1))
    far_z = min(-.3, float(contour[:, 1].min()-.1)) if upper else max(.3, float(contour[:, 1].max()+.1))
    polygon = np.vstack(([contour[0, 0], far_z], contour,
                         [far_x, contour[-1, 1]], [far_x, far_z]))
    return polygon, contour


def segment_in_channel(a, b, polygon):
    """Certify the whole projected segment, including nonconvex recesses."""
    a, b = np.asarray(a), np.asarray(b)
    direction = b-a
    cross = lambda u, v: u[0]*v[1]-u[1]*v[0]
    events = [0., 1.]
    for c, d in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = d-c
        denominator = cross(direction, edge)
        if abs(denominator)>1.e-16:
            t = cross(c-a, edge)/denominator
            u = cross(c-a, direction)/denominator
            if 0. <= t <= 1. and 0. <= u <= 1.:
                events.append(t)
    events = np.unique(events)
    parameters = np.r_[events, .5*(events[:-1]+events[1:])]
    return bool(polygon_membership(a+parameters[:, None]*direction, polygon).all())


def triangles_in_channel(triangles_body, polygon):
    """Audit spatial triangles against a laterally extruded simple polygon.

    For a simple polygon without holes, containment of each triangle boundary
    implies containment of its interior. Y remains unconstrained by the contact
    channel, allowing a crosswise handle; solid/scene checks remain separate.
    """
    triangles = np.asarray(triangles_body, dtype=np.float64)[..., [0, 2]]
    edges = triangles[:, [[0,1], [1,2], [2,0]]].reshape(-1, 2, 2)
    a = edges[:, 0]; direction = edges[:, 1]-a
    good = polygon_membership(a, polygon) & polygon_membership(edges[:, 1], polygon)
    ambiguous = np.zeros(len(edges), dtype=bool)
    # Vectorize ordinary crossings over all edges. Only vertex/tangent events
    # need the slower interval oracle; most spatial CAD edges never cross the
    # channel boundary. This optimization is offline only.
    for c, d in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = d-c
        denominator = direction[:, 0]*edge[1]-direction[:, 1]*edge[0]
        nonparallel = np.abs(denominator)>1.e-16
        safe = np.where(nonparallel, denominator, 1.)
        offset = c-a
        t = (offset[:, 0]*edge[1]-offset[:, 1]*edge[0])/safe
        u = (offset[:, 0]*direction[:, 1]-offset[:, 1]*direction[:, 0])/safe
        proper = nonparallel & (t>1.e-10) & (t<1.-1.e-10) & (u>1.e-10) & (u<1.-1.e-10)
        good &= ~proper
        ambiguous |= nonparallel & (t>=0.) & (t<=1.) & (u>=0.) & (u<=1.) & ~proper
    for index in np.flatnonzero(good & ambiguous):
        good[index] = segment_in_channel(*edges[index], polygon)
    return good.reshape(-1, 3).all(-1)
