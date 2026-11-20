"""Actual horizontal free-jamb clearance, shared by offline and runtime.

Inputs are enabled collider surfaces, never a width*sin(angle) surrogate.
Sections are cached in the closed-door frame; only the panel rotates per query.
"""
from dataclasses import dataclass
import math
import numpy as np

CONDITION_TYPE = 'free_jamb_clearance_m'
DEFAULT_CLEARANCES_M = (.08, .12, .16, .20)
DEFAULT_HEIGHT_M = 1.0
TYPICAL_DOOR_WIDTH_M = .90
WIDTH_POLICY = 'typical_offline_actual_runtime'


def _segments(value):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 3 or value.shape[1:] != (2, 2) or not np.isfinite(value).all():
        raise ValueError('Expected finite [edge,2,2] horizontal segments')
    return value


def horizontal_section(vertices, faces, height):
    """Intersect original triangles with a horizontal plane without hull fitting."""
    triangles = np.asarray(vertices, dtype=float)[np.asarray(faces, dtype=int)]
    triangles = triangles[(triangles[:, :, 2].min(1) <= height) &
                          (triangles[:, :, 2].max(1) >= height)]
    result = []
    for tri in triangles:
        points = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = tri[i], tri[j]
            if abs(b[2]-a[2]) < 1e-12:
                if abs(a[2]-height) < 1e-10:
                    result.append(np.stack((a[:2], b[:2])))
                continue
            t = (height-a[2])/(b[2]-a[2])
            if -1e-10 <= t <= 1+1e-10:
                points.append(a[:2]+t*(b-a)[:2])
        if len(points) >= 2:
            points = np.unique(np.round(points, 10), axis=0)
            if len(points) == 2:
                result.append(points)
    return np.asarray(result).reshape(-1, 2, 2)


def polygon_segments(points):
    points = np.asarray(points, dtype=float)
    return np.stack((points, np.roll(points, -1, axis=0)), axis=1)


def _contains(segments, points):
    # Even/odd rule on a mesh section; duplicate shared edges cancel naturally.
    _, degree = np.unique(np.round(segments.reshape(-1, 2), 8), axis=0, return_counts=True)
    if (degree % 2).any():
        # A trimmed/open surface has no enclosed interior. Keep its edges only.
        return np.zeros(len(points), dtype=bool)
    a, b = segments[:, 0], segments[:, 1]
    # Horizontal edges never cross the ray. Batch points to avoid Python loops
    # over detailed CAD sections while bounding temporary memory.
    active = np.abs(b[:, 1]-a[:, 1]) > 1e-14
    a, b = a[active], b[active]
    result = np.zeros(len(points), dtype=bool)
    for offset in range(0, len(points), 128):
        q = points[offset:offset+128, None]
        crosses = (a[None, :, 1] > q[..., 1]) != (b[None, :, 1] > q[..., 1])
        x = a[None, :, 0]+(q[..., 1]-a[None, :, 1])*(b-a)[None, :, 0]/(b-a)[None, :, 1]
        result[offset:offset+128] = np.count_nonzero(crosses & (x > q[..., 0]), axis=1) % 2
    return result


def section_distance(panel, frame):
    """Exact segment distance with crossing and solid-containment checks.

    Each component must be the section of one solid mesh. Missing surfaces
    return NaN, never infinity or a fabricated safe opening.
    """
    panel = tuple(_segments(s) for s in panel if len(s))
    frame = tuple(_segments(s) for s in frame if len(s))
    if not panel or not frame:
        return float('nan')
    ps, fs = np.concatenate(panel), np.concatenate(frame)
    # Containment matters even when no boundary edges intersect.
    if any(_contains(s, ps[:, 0]).any() for s in frame) or any(
            _contains(s, fs[:, 0]).any() for s in panel):
        return 0.
    best = float('inf')
    def cross(a, b):
        return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
    def point_edge(p, a, b):
        d = b-a
        t = np.clip(((p-a)*d).sum(-1)/np.maximum((d*d).sum(-1), 1e-30), 0, 1)
        return np.linalg.norm(p-a-t[..., None]*d, axis=-1)
    for offset in range(0, len(ps), 64):
        a, b = ps[offset:offset+64, 0, None], ps[offset:offset+64, 1, None]
        c, d = fs[None, :, 0], fs[None, :, 1]
        denom = cross(b-a, d-c)
        valid = np.abs(denom) > 1e-14
        safe = np.where(valid, denom, 1.)
        t, u = cross(c-a, d-c)/safe, cross(c-a, b-a)/safe
        if (valid & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)).any():
            return 0.
        best = min(best, *(float(x.min()) for x in (
            point_edge(a, c, d), point_edge(b, c, d),
            point_edge(c, a, b), point_edge(d, a, b))))
    return best


@dataclass(frozen=True)
class GapSection:
    """Closed panel and free-side frame sections in hinge-origin world XY."""
    panel: tuple
    frame: tuple
    hinge_xy: tuple = (0., 0.)
    height_m: float = DEFAULT_HEIGHT_M

    def measure(self, signed_angle_rad):
        if not math.isfinite(signed_angle_rad):
            return float('nan')
        c, s = math.cos(signed_angle_rad), math.sin(signed_angle_rad)
        rotation = np.array([[c, -s], [s, c]])
        origin = np.asarray(self.hinge_xy)
        panel = tuple((part-origin)@rotation.T+origin for part in self.panel)
        return section_distance(panel, self.frame)

    def angle_for_clearance(self, target_m, *, direction=-1, max_angle_deg=30.,
                            angle_step_deg=.25, tolerance_m=1e-7):
        """First sampled outward crossing, refined without assuming global monotonicity.

        Scan intervals before bisection: shaped frames can have nonmonotone gaps.
        Failure to reach the requested opening is explicit, not an asin fallback.
        """
        if (not math.isfinite(target_m) or target_m <= 0 or direction not in (-1, 1)
                or not 0 < angle_step_deg <= max_angle_deg <= 180):
            raise ValueError('Invalid clearance inversion parameters')
        lower, last = 0., self.measure(0.)
        if not math.isfinite(last):
            raise ValueError('Missing panel/free-jamb section at measurement height')
        if last >= target_m:
            return 0.
        for upper in np.linspace(0, max_angle_deg, math.ceil(max_angle_deg/angle_step_deg)+1)[1:]:
            value = self.measure(direction*math.radians(upper))
            if not math.isfinite(value):
                raise ValueError('Missing section during clearance inversion')
            if value >= target_m:
                for _ in range(40):
                    mid = (lower+upper)/2
                    value = self.measure(direction*math.radians(mid))
                    if value >= target_m:
                        upper = mid
                    else:
                        lower = mid
                    if upper-lower < 1e-9:
                        break
                return float(upper)
            lower = upper
        raise ValueError(f'Clearance {target_m:g}m not reached before {max_angle_deg:g}deg')


def canonical_gap_section(width, *, center_x_m=-.02, depth_m=.10,
                          opening_height_m=1.75, side_span_m=2., top_span_m=1.,
                          height_m=DEFAULT_HEIGHT_M, panel_half_thickness_m=.02,
                          panel_center_normal_offset_m=-.02):
    """The actual analytic panel/jamb solids used by the offline builder."""
    if not all(math.isfinite(v) for v in (width, height_m, center_x_m, depth_m,
            opening_height_m, side_span_m, top_span_m, panel_half_thickness_m,
            panel_center_normal_offset_m)) or min(width, depth_m, side_span_m,
            opening_height_m, panel_half_thickness_m) <= 0:
        raise ValueError('Invalid canonical geometry')
    if not 0 < height_m < opening_height_m:
        raise ValueError('Measurement height must lie inside the doorway')
    x = panel_center_normal_offset_m
    t = panel_half_thickness_m
    panel = polygon_segments([[x-t, 0], [x+t, 0], [x+t, width], [x-t, width]])
    lo, hi = center_x_m-depth_m/2, center_x_m+depth_m/2
    frame = polygon_segments([[lo, width], [hi, width], [hi, width+side_span_m], [lo, width+side_span_m]])
    return GapSection((panel,), (frame,), height_m=height_m)
