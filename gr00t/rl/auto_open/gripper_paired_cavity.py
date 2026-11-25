"""Bounded paired-jaw cavity candidate, for offline geometry review only.

Unlike the rejected single-jaw envelopes, no direction is extruded. The actual
posed inner CAD of BOTH jaws bounds the candidate at the mouth, rear and sides.
Convexification can bridge physical solids; original solid collision remains
independent. Exterior probe and complete-width audits are required before this
candidate can be used in a planner. This module has no production callers.
"""
import numpy as np
from scipy.spatial import ConvexHull
import warp as wp


@wp.kernel
def _vertical_gap(fixed: wp.uint64, moving: wp.uint64,
                  points: wp.array(dtype=wp.vec3), below: float, above: float,
                  check_mouth: int, mouth_a: wp.vec3, mouth_b: wp.vec3,
                  result: wp.array(dtype=wp.int32)):
    i = wp.tid(); p = points[i]
    floor = wp.mesh_query_ray(fixed, p, wp.vec3(0., 0., -1.), above-below)
    lower_mover = wp.mesh_query_ray(moving, p, wp.vec3(0., 0., -1.), above-below)
    ceiling = wp.mesh_query_ray(moving, p, wp.vec3(0., 0., 1.), above-below)
    upper_fixed = wp.mesh_query_ray(fixed, p, wp.vec3(0., 0., 1.), above-below)
    good = bool(floor.result)
    if lower_mover.result and lower_mover.t > 1.e-7:
        good = good and floor.result and floor.t <= lower_mover.t+1.e-7
    if upper_fixed.result and upper_fixed.t > 1.e-7:
        good = good and ceiling.result and ceiling.t <= upper_fixed.t+1.e-7
    if check_mouth != 0:
        # Rear connecting walls can belong to either jaw and wrap underneath
        # the air pocket. Vertical boundary ownership is only a diagnostic;
        # when a bounded mouth is supplied, actual unobstructed mouth access
        # defines the cavity instead. The caller MUST also apply the paired
        # hull and exterior support limits (this oracle alone is unbounded).
        visible = bool(False)
        for j in range(3):
            target = mouth_a+(mouth_b-mouth_a)*(float(j+1)*.25)
            target[1] = p[1]
            delta = target-p; length = wp.length(delta)
            if length <= 2.e-6:
                visible = True
            else:
                direction = delta/length
                origin = p+direction*1.e-6
                first = wp.mesh_query_ray(fixed, origin, direction, length-2.e-6)
                second = wp.mesh_query_ray(moving, origin, direction, length-2.e-6)
                if not first.result and not second.result:
                    visible = True
        good = visible
    result[i] = wp.int32(good)


class PhysicalJawGap:
    """Offline vertical free-gap oracle using both COMPLETE physical solids.

    A bounded inner hull can also bridge a non-contact drive recess. Requiring
    Without a mouth segment, free air whose first lower boundary is fixed and first upper boundary is
    moving removes that erroneous exemption. Cast from the query point: a
    global top/bottom silhouette wrongly closes genuine re-entrant jaw pockets.
    Where one jaw ends before the other, the bounded
    mouth hull still limits the opening. The fixed floor must exist in the
    column. With a mouth segment, visibility to that segment replaces vertical
    ownership, so genuine wrapped rear walls are not lost. This visibility MUST
    be intersected with the paired hull and exterior support limits. BVH ray
    traversal is strictly offline preprocessing.
    """
    def __init__(self, fixed_triangles, moving_triangles, *, mouth_segment=None, device='cpu'):
        self.device = device; self.storage = []; bounds = []
        self.mouth_segment = (np.zeros((2, 3)) if mouth_segment is None
                              else np.asarray(mouth_segment, dtype=np.float32))
        self.check_mouth = int(mouth_segment is not None)
        for triangles in (fixed_triangles, moving_triangles):
            triangles = np.asarray(triangles, dtype=np.float32).reshape(-1, 3, 3)
            p = wp.array(triangles.reshape(-1, 3), dtype=wp.vec3, device=device)
            indices = wp.array(np.arange(triangles.size//3, dtype=np.int32),
                               dtype=wp.int32, device=device)
            self.storage.append((p, indices, wp.Mesh(p, indices)))
            bounds.append(triangles[..., 2])
        self.below = float(min(t.min() for t in bounds)-.1)
        self.above = float(max(t.max() for t in bounds)+.1)

    def contains(self, points):
        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        if not len(points):
            return np.empty(0, dtype=bool)
        pp = wp.array(points, dtype=wp.vec3, device=self.device)
        result = wp.empty(len(points), dtype=wp.int32, device=self.device)
        wp.launch(_vertical_gap, dim=len(points), inputs=[self.storage[0][2].id,
            self.storage[1][2].id, pp, self.below, self.above,
            self.check_mouth, wp.vec3(*self.mouth_segment[0]),
            wp.vec3(*self.mouth_segment[1]), result], device=self.device)
        return result.numpy().astype(bool)


def exterior_support_planes(body_points, *, moving, rotation=None, translation=None):
    """Five body-attached exterior limits, excluding only the inward Z side.

    A paired inner hull alone can bridge ABOVE a nearly closed upper jaw or
    BEHIND its drive. These planes forbid those exemptions even if another
    jaw's inner vertices extend there. Bounds come from original physical CAD.
    """
    points = np.asarray(body_points, dtype=np.float64).reshape(-1, 3)
    low, high = points.min(0), points.max(0)
    normals = np.array([[-1., 0., 0.], [1., 0., 0.],
                        [0., -1., 0.], [0., 1., 0.],
                        [0., 0., 1. if moving else -1.]])
    offsets = np.array([low[0], -high[0], low[1], -high[1],
                        -high[2] if moving else low[2]])
    rotation = np.eye(3) if rotation is None else np.asarray(rotation)
    translation = np.zeros(3) if translation is None else np.asarray(translation)
    world_normals = normals@rotation.T
    return np.column_stack((world_normals, offsets-world_normals@translation))


def paired_cavity_planes(fixed_inner, moving_inner, *, exterior_planes,
                         hinge_origin=(0., 0., 0.)):
    """Halfspaces of the bounded hull of the two posed inner surfaces.

    Both inputs must already be in the SAME hinge-aligned frame (+X toward
    the fingers) at the CURRENT opening. The cavity ends behind at the hinge;
    drive-side air behind the joint is not part of the clamping cavity.
    This is a finite full-width candidate, not an unbounded per-jaw exemption.
    """
    surfaces = [np.asarray(t, dtype=np.float64) for t in (fixed_inner, moving_inner)]
    for surface in surfaces:
        if (surface.ndim != 3 or surface.shape[1:] != (3, 3)
                or not len(surface) or not np.isfinite(surface).all()):
            raise ValueError('Two nonempty, finite posed inner triangle surfaces are required')
    points = np.unique(np.concatenate(surfaces).reshape(-1, 3), axis=0)
    exterior_planes = np.asarray(exterior_planes, dtype=np.float64)
    if exterior_planes.ndim != 2 or exterior_planes.shape[1] != 4 or not len(exterior_planes):
        raise ValueError('Body-attached exterior support limits are required')
    rear = np.array([[-1., 0., 0., float(hinge_origin[0])]])
    return np.concatenate((rear, exterior_planes,
                           np.unique(np.round(ConvexHull(points).equations, 13), axis=0)))


def cavity_membership(points, planes, *, tolerance=1.e-9):
    points = np.asarray(points, dtype=np.float64)
    inside = np.ones(len(points), dtype=bool)
    for plane in np.asarray(planes):
        active = np.flatnonzero(inside)
        if not len(active):
            break
        inside[active] = points[active]@plane[:3]+plane[3] <= tolerance
    return inside


def carve_added_margin(base_added_margin, cavity):
    """Remove ONLY candidate-cavity cells; preserve all exterior cells exactly.

    Original physical solids must be checked separately, never passed as the
    removable added margin. No dilation or numerical reserve may regrow inward.
    """
    base = np.asarray(base_added_margin, dtype=bool)
    cavity = np.asarray(cavity, dtype=bool)
    if base.shape != cavity.shape:
        raise ValueError('Margin and cavity masks must have the same grid')
    return base & ~cavity


class PairedCavity:
    """Offline candidate combining all bounds and physical mouth visibility.

    Use this composition rather than the visibility oracle alone. All geometry
    must share the current posed frame. No production query calls this class.
    """
    def __init__(self, fixed_inner, moving_inner, fixed_solids, moving_solids,
                 *, exterior_planes, mouth_segment, device='cpu'):
        self.planes = paired_cavity_planes(fixed_inner, moving_inner,
                                           exterior_planes=exterior_planes)
        self.visibility = PhysicalJawGap(fixed_solids, moving_solids,
                                         mouth_segment=mouth_segment, device=device)

    def contains(self, points):
        points = np.asarray(points).reshape(-1, 3)
        inside = cavity_membership(points, self.planes)
        selected = np.flatnonzero(inside)
        if len(selected):
            inside[selected] = self.visibility.contains(points[selected])
        return inside


def mouth_visible_inner_faces(triangles, visibility, mouth_segment, *, offset=1.e-5):
    """Offline labels from the complete skin, without the old inner mask.

    A whole face qualifies only when all seven interior-biased probes face
    the mouth and have an unobstructed segment to it. Mixed faces remain
    unresolved and are returned separately for geometric subdivision, never
    silently exempted. These labels alone do not certify cavity completeness.
    """
    triangles = np.asarray(triangles, dtype=np.float64)
    normal = np.cross(triangles[:, 1]-triangles[:, 0],
                      triangles[:, 2]-triangles[:, 0])
    length = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(length[:, None], 1.e-30)
    center = triangles.mean(1)
    samples = np.stack((center, .98*triangles[:, 0]+.02*center,
        .98*triangles[:, 1]+.02*center, .98*triangles[:, 2]+.02*center,
        .49*(triangles[:, 0]+triangles[:, 1])+.02*center,
        .49*(triangles[:, 1]+triangles[:, 2])+.02*center,
        .49*(triangles[:, 2]+triangles[:, 0])+.02*center), axis=1)
    probes = samples+normal[:, None]*offset
    target = np.broadcast_to(np.asarray(mouth_segment).mean(0), probes.shape).copy()
    target[..., 1] = probes[..., 1]
    facing = ((target-probes)*normal[:, None]).sum(-1) > 1.e-8
    seen = np.zeros(facing.shape, dtype=bool)
    candidates = facing & (length[:, None] > 1.e-20)
    seen[candidates] = visibility.contains(probes[candidates])
    return seen.all(1), seen.any(1) & ~seen.all(1)
