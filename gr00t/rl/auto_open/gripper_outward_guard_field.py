"""Offline distances to ADDED outward guard cubes, not to buried outer faces.

Experimental until the paired-cavity and whole-skin audits pass. This module
does not change production field selection. Its output uses the existing scalar
and vec3-gradient ClearanceField representation and the same runtime lookup.
Original physical-solid collision is independent and must always remain active.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull


def cubes_inside_convex_parts(centres, parts, half_width, *, tolerance=1.e-12):
    """Certify entire axis-aligned cubes inside at least one original solid.

    Merely testing their centres would remove boundary-straddling cubes and
    leave holes in the external safety margin. For a plane n.x+b<=0, the cube
    maximum is n.c+b+half_width*sum(abs(n)); every plane must contain the cube.
    Work here is offline only. No surface or physical solid is modified.
    """
    centres = np.asarray(centres, dtype=np.float64).reshape(-1, 3)
    inside = np.zeros(len(centres), dtype=bool)
    for part in parts:
        part = np.asarray(part, dtype=np.float64)
        candidates = np.flatnonzero(~inside &
            (centres >= part.min(0)+half_width-tolerance).all(1) &
            (centres <= part.max(0)-half_width+tolerance).all(1))
        if not len(candidates):
            continue
        good = np.ones(len(candidates), dtype=bool)
        for plane in ConvexHull(part).equations:
            active = np.flatnonzero(good)
            if not len(active):
                break
            maximum = (centres[candidates[active]]@plane[:3]+plane[3]
                       +half_width*np.abs(plane[:3]).sum())
            good[active] = maximum <= tolerance
        inside[candidates[good]] = True
    return inside


def added_guard_mask(outer_distance, cavity, fully_inside_solid, step,
                     *, margin=.01, numerical_reserve=2.e-6):
    """Closed guard cubes; carve only cavity cubes and certified solid cubes.

    Padding by the half diagonal covers the continuous 10mm exterior shell
    before carving. A cube certified wholly inside an original physical solid
    cannot contribute an exterior safety margin and is excluded from the ADDED
    guard. Physical-solid collision must still run separately.
    """
    outer_distance = np.asarray(outer_distance)
    cavity = np.asarray(cavity, dtype=bool)
    solid = np.asarray(fully_inside_solid, dtype=bool)
    if outer_distance.shape != cavity.shape or solid.shape != cavity.shape:
        raise ValueError('All masks must use the same spatial grid')
    if step <= 0 or margin <= 0 or numerical_reserve < 0:
        raise ValueError('Positive grid step/margin and nonnegative reserve required')
    radius = np.sqrt(3.)*step*.5
    return (outer_distance < margin+radius+numerical_reserve) & ~cavity & ~solid


def guard_node_values(guard, step, *, margin=.01, cap=.03):
    """Lower bounds on margin + signed distance to the closed guard-cube union.

    The old caller still accepts values >=margin after its SAME nearest-node
    and complete-handle covering deductions. This offsets a signed guard
    distance for compatibility; it does not impose another 10mm guard buffer.
    Outside a guard cube union, nearest occupied centre distance minus its
    half diagonal is a lower bound. Inside, a nearest empty centre lies in the
    complement, so its negative distance is a lower bound. Grid exterior is
    empty; padding ensures inside values also use that complement.
    """
    guard = np.asarray(guard, dtype=bool)
    if guard.ndim != 3 or step <= 0 or cap <= margin:
        raise ValueError('A 3D mask, positive step and cap greater than margin are required')
    if not guard.any():
        return np.full(guard.shape, cap, dtype=np.float32)
    outside = distance_transform_edt(~guard)*step-np.sqrt(3.)*step*.5
    padded = np.pad(guard, 1, constant_values=False)
    inside = distance_transform_edt(padded)[1:-1, 1:-1, 1:-1]*step
    signed_lower = np.where(guard, -inside, np.maximum(0., outside))
    return np.minimum(cap, margin+signed_lower).astype(np.float32)


def guard_domain_padding(guard, step, *, required=.02):
    """Certify the positive far-field fallback at EVERY grid-domain boundary.

    Nearest-node lookup exits the grid half a cell past its extreme centres;
    a guard cube also extends half a cell past its centre. These halves cancel,
    leaving the occupied-index separation times step as a conservative bound.
    """
    guard = np.asarray(guard, dtype=bool)
    if guard.ndim != 3 or step <= 0:
        raise ValueError('A three-dimensional mask and positive step are required')
    if not guard.any():
        return np.inf
    indices = np.where(guard)
    gap = min(min(int(i.min()), len_axis-1-int(i.max()))
              for i, len_axis in zip(indices, guard.shape))*step
    if gap+1.e-12 < required:
        raise ValueError(f'Guard domain padding {gap:.9g}m is below fallback {required:.9g}m')
    return float(gap)
