"""REJECTED experiment: this envelope also removes exterior clearance.

Do not connect this model to the clearance cache or production planner.
Kept only to reproduce and diagnose the rejected v12 drawings.

Offline, full-width inner-cavity envelope for the experimental guard.

The contact cavity is an explicit volume, rather than a nearest-surface vote.
Each jaw's complete inner CAD contributes to a convex envelope continued toward
the mouth (+X) and toward the opposing jaw (+Z fixed / -Z moving). Convexification
intentionally bridges small re-entrant steps in the contact cavity. Original
physical-solid penetration checks remain independent and must never be exempted.

No Y extrusion is used: real full-width CAD vertices define the lateral boundary.
This changes the cached guard model, not the online query or search budget.
"""
import numpy as np
from scipy.spatial import ConvexHull


def cavity_envelope_planes(inner_triangles, *, moving, reach=.3):
    """Return inward-cavity halfspaces in the jaw's own body coordinates.

    The finite reach must contain the complete field domain. This is a deliberate
    CAD envelope model, not a claim that every nonconvex CAD feature is convex.
    """
    triangles = np.asarray(inner_triangles, dtype=np.float64)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles):
        raise ValueError('A nonempty full 3D inner triangle surface is required')
    if not np.isfinite(triangles).all() or reach <= 0:
        raise ValueError('Finite CAD and positive envelope reach are required')
    points = np.unique(triangles.reshape(-1, 3), axis=0)
    forward = np.array([reach, 0., 0.])
    inward = np.array([0., 0., -reach if moving else reach])
    hull = ConvexHull(np.concatenate((points, points+forward,
                                     points+inward, points+forward+inward)))
    return np.unique(np.round(hull.equations, 13), axis=0)


def points_in_cavity(points, planes, *, tolerance=1.e-9):
    """Evaluate cached preprocessing points without a points-by-faces matrix."""
    points = np.asarray(points, dtype=np.float64)
    planes = np.asarray(planes, dtype=np.float64)
    inside = np.ones(len(points), dtype=bool)
    for plane in planes:
        candidates = np.flatnonzero(inside)
        if not len(candidates):
            break
        inside[candidates] = (points[candidates]@plane[:3]+plane[3] <= tolerance)
    return inside
