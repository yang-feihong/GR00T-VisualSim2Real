"""Authored horizontal sections for the shared full-geometry GPU backend.

Host code only extracts/validates geometry; gap distances and inverse targets
are computed by GapClearanceGPU.
"""
from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class GapSection:
    """Immutable authored sections; distance queries belong to GapClearanceGPU."""
    panel: tuple
    frame: tuple
    hinge_xy: tuple = (0., 0.)
    height_m: float = DEFAULT_HEIGHT_M
    width_m: float = field(kw_only=True)
    thickness_m: float = field(kw_only=True)

    def __post_init__(self):
        if not (math.isfinite(self.width_m) and self.width_m > 0
                and math.isfinite(self.thickness_m) and self.thickness_m > 0):
            raise ValueError("Expected positive finite door width and full thickness")
        for role in ("panel", "frame"):
            parts = []
            for part in getattr(self, role):
                edges = _segments(part).copy()
                if len(edges):
                    edges.setflags(write=False)
                    parts.append(edges)
            object.__setattr__(self, role, tuple(parts))
        if np.asarray(self.hinge_xy).shape != (2,) or not np.isfinite(self.hinge_xy).all():
            raise ValueError("Expected a finite XY hinge origin")
        object.__setattr__(self, "hinge_xy", tuple(float(v) for v in self.hinge_xy))
        if not math.isfinite(self.height_m):
            raise ValueError("Expected a finite section height")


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
    return GapSection((panel,), (frame,), height_m=height_m,
                      width_m=width, thickness_m=2*t)
