"""One CUDA backend for exact free-jamb section distance and angle inversion.

USD reading/section extraction happens once on the host. All distance,
intersection, containment and inverse queries execute on the selected GPU.
"""
import math
import numpy as np
import torch
import warp as wp

BACKEND_VERSION = "warp_full_section_gpu_angle_width_cap_v2"

@wp.func
def _rotate(p: wp.vec2, c: float, s: float):
    return wp.vec2(c * p[0] - s * p[1], s * p[0] + c * p[1])


@wp.func
def _cross(a: wp.vec2, b: wp.vec2):
    return a[0] * b[1] - a[1] * b[0]


@wp.func
def _point_edge_distance(p: wp.vec2, a: wp.vec2, b: wp.vec2):
    d = b - a
    t = wp.clamp(wp.dot(p - a, d) / wp.max(wp.dot(d, d), 1.e-30), 0., 1.)
    return wp.length(p - a - t * d)


@wp.kernel
def _distance_kernel(
    angles: wp.array(dtype=float), rows: wp.array(dtype=int),
    edges: wp.array2d(dtype=wp.vec2), offsets: wp.array2d(dtype=int),
    counts: wp.array2d(dtype=int), out: wp.array(dtype=float), section_count: int,
):
    query, index = wp.tid()
    row = rows[query]
    if row < 0 or row >= section_count or not wp.isfinite(angles[query]):
        return
    panel_count, frame_count = counts[row, 0], counts[row, 1]
    if index < panel_count and frame_count > 0:
        c, s = wp.cos(angles[query]), wp.sin(angles[query])
        edge = offsets[row, 0] + index
        a, b = _rotate(edges[edge, 0], c, s), _rotate(edges[edge, 1], c, s)
        best = float(1.e20)
        for j in range(frame_count):
            other = offsets[row, 1] + j
            v, w = edges[other, 0], edges[other, 1]
            denominator = _cross(b - a, w - v)
            if wp.abs(denominator) > 1.e-14:
                t = _cross(v - a, w - v) / denominator
                u = _cross(v - a, b - a) / denominator
                if t >= 0. and t <= 1. and u >= 0. and u <= 1.:
                    best = 0.
            best = wp.min(best, wp.min(
                wp.min(_point_edge_distance(a, v, w), _point_edge_distance(b, v, w)),
                wp.min(_point_edge_distance(v, a, b), _point_edge_distance(w, a, b)),
            ))
        wp.atomic_min(out, query, best)


@wp.kernel
def _containment_kernel(
    angles: wp.array(dtype=float), rows: wp.array(dtype=int),
    edges: wp.array2d(dtype=wp.vec2), offsets: wp.array2d(dtype=int),
    counts: wp.array2d(dtype=int), part_offsets: wp.array(dtype=int),
    part_counts: wp.array(dtype=int), part_closed: wp.array(dtype=int),
    role_parts: wp.array3d(dtype=int), out: wp.array(dtype=float), section_count: int,
):
    query, index, role = wp.tid()
    row = rows[query]
    if row < 0 or row >= section_count or not wp.isfinite(angles[query]):
        return
    if counts[row, 0] == 0 or counts[row, 1] == 0:
        return
    if index < counts[row, role]:
        c, s = wp.cos(angles[query]), wp.sin(angles[query])
        p = edges[offsets[row, role] + index, 0]
        if role == 0:
            p = _rotate(p, c, s)
        else:
            # Test frame points in the panel's closed reference frame.
            p = _rotate(p, c, -s)
        other = 1 - role
        for part in range(role_parts[row, other, 1]):
            z = role_parts[row, other, 0] + part
            if part_closed[z] != 0:
                parity = int(0)
                for j in range(part_counts[z]):
                    edge = part_offsets[z] + j
                    a, b = edges[edge, 0], edges[edge, 1]
                    if (a[1] > p[1]) != (b[1] > p[1]):
                        x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                        if x > p[0]:
                            parity = 1 - parity
                if parity == 1:
                    wp.atomic_min(out, query, 0.)


@wp.kernel
def _cap_kernel(angles: wp.array(dtype=float), rows: wp.array(dtype=int),
                limits: wp.array(dtype=wp.vec2), out: wp.array(dtype=float)):
    query = wp.tid()
    # Invalid rows/geometry remain nonfinite and are converted to NaN by measure.
    if wp.isfinite(out[query]):
        size = limits[rows[query]]
        cap = wp.max(0., wp.abs(angles[query]) * size[0] - size[1])
        out[query] = wp.min(out[query], cap)


class GapClearanceGPU:
    """Persistent packed geometry, indexed by FSM environment row.

    Angles are signed world-Z rotations in radians. Queries stay on this
    instance's CUDA device; no CPU fallback or approximate lookup is used.
    """

    def __init__(self, sections, *, device="cuda"):
        wp.init()
        self.device = torch.empty(0, device=device).device
        if self.device.type != "cuda":
            raise ValueError("Door-gap geometry requires a CUDA device")
        self.sections = tuple(sections)
        if not self.sections:
            raise ValueError("Door-gap backend requires at least one section")
        self._limits_tensor = torch.tensor(
            [(s.width_m, s.thickness_m) for s in self.sections],
            device=self.device, dtype=torch.float32)
        self._limits = wp.from_torch(self._limits_tensor, dtype=wp.vec2)
        edges, offsets, counts = [], [], []
        part_offsets, part_counts, part_closed, role_parts = [], [], [], []
        for section in self.sections:
            section_offsets, section_counts, parts_by_role = [], [], []
            origin = np.asarray(section.hinge_xy, dtype=np.float64)
            for parts in (section.panel, section.frame):
                section_offsets.append(len(edges))
                section_counts.append(sum(map(len, parts)))
                parts_by_role.append([len(part_offsets), len(parts)])
                for part in parts:
                    local = part - origin
                    part_offsets.append(len(edges))
                    part_counts.append(len(local))
                    _, degree = np.unique(
                        np.round(local.reshape(-1, 2), 8), axis=0,
                        return_counts=True,
                    )
                    part_closed.append(int(not (degree % 2).any()))
                    edges.extend(local)
            offsets.append(section_offsets)
            counts.append(section_counts)
            role_parts.append(parts_by_role)
        self._max_panel_edges = max(c[0] for c in counts)
        self._max_edges = max(max(c) for c in counts)
        self._tensors = [
            torch.tensor(np.asarray(edges).reshape(-1, 2, 2), device=self.device,
                         dtype=torch.float32),
            *[torch.tensor(value, device=self.device, dtype=torch.int32)
              for value in (offsets, counts, part_offsets, part_counts,
                            part_closed, role_parts)],
        ]
        self._arrays = [wp.from_torch(self._tensors[0], dtype=wp.vec2)] + [
            wp.from_torch(t, dtype=wp.int32) for t in self._tensors[1:]
        ]

    def measure(self, signed_angles_rad, rows):
        """Return complete geometric distances, or NaN for invalid geometry/input."""
        if signed_angles_rad.device != self.device or rows.device != self.device:
            raise ValueError("Door-gap queries must reside on the backend CUDA device")
        if signed_angles_rad.ndim != 1 or rows.shape != signed_angles_rad.shape:
            raise ValueError("Expected equally sized 1D door angles and section rows")
        if rows.dtype not in (torch.int32, torch.int64):
            raise ValueError("Door-gap section rows must be integer indices")
        angles = signed_angles_rad.to(dtype=torch.float32).contiguous()
        rows = rows.to(dtype=torch.int32).contiguous()
        distances = torch.full_like(angles, torch.inf)
        if len(angles) and self._max_panel_edges and self._max_edges:
            a = wp.from_torch(angles, dtype=wp.float32)
            ids = wp.from_torch(rows, dtype=wp.int32)
            out = wp.from_torch(distances, dtype=wp.float32)
            edges, offsets, counts, part_offsets, part_counts, closed, roles = self._arrays
            stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
            wp.launch(
                _distance_kernel, dim=(len(angles), self._max_panel_edges),
                inputs=[a, ids, edges, offsets, counts, out, len(self.sections)],
                device=str(self.device), stream=stream,
            )
            wp.launch(
                _containment_kernel, dim=(len(angles), self._max_edges, 2),
                inputs=[a, ids, edges, offsets, counts, part_offsets,
                        part_counts, closed, roles, out, len(self.sections)],
                device=str(self.device), stream=stream,
            )
            wp.launch(_cap_kernel, dim=len(angles), inputs=[a, ids, self._limits, out],
                      device=str(self.device), stream=stream)
        return torch.where(torch.isfinite(distances), distances, torch.nan)

    def angles_for_clearance(
        self, targets_m, rows, directions, *, max_angle_deg=30., angle_step_deg=.25,
        allow_unreachable=False,
    ):
        """First sampled crossing, then batched full-geometry bisection (radians).

        The scan preserves shaped-frame/nonmonotone behavior. It is an exact
        query at every sampled/refined angle, not interpolation of a gap table.
        """
        if not 0 < angle_step_deg <= max_angle_deg <= 180:
            raise ValueError("Invalid clearance inversion angle range")
        if any(t.device != self.device for t in (targets_m, rows, directions)):
            raise ValueError("Clearance inversion requires backend CUDA inputs")
        if targets_m.ndim != 1 or rows.shape != targets_m.shape or directions.shape != rows.shape:
            raise ValueError("Expected equally sized targets, rows and directions")
        if not bool((torch.isfinite(targets_m) & (targets_m > 0)
                     & ((directions == -1) | (directions == 1))).all()):
            raise ValueError("Invalid clearance inversion targets or directions")
        targets = targets_m.to(dtype=torch.float32)
        if not len(targets):
            return targets.clone()
        count = math.ceil(max_angle_deg / angle_step_deg) + 1
        sweep = torch.linspace(0., math.radians(max_angle_deg), count,
                               device=self.device, dtype=torch.float32)
        queries = directions[:, None] * sweep[None]
        values = self.measure(
            queries.flatten(), rows[:, None].expand(-1, count).reshape(-1),
        ).reshape(-1, count)
        finite = torch.isfinite(values).all(-1)
        if not allow_unreachable and not bool(finite.all()):
            raise ValueError("Missing panel/free-jamb section at measurement height")
        crossed = values >= targets[:, None]
        found = crossed.any(-1)
        if not allow_unreachable and not bool(found.all()):
            missing = torch.where(~found)[0].cpu().tolist()
            raise ValueError(f"Clearance not reached before {max_angle_deg:g}deg; query rows {missing}")
        first = crossed.int().argmax(-1)
        lower = sweep[(first - 1).clamp_min(0)]
        upper = sweep[first]
        for _ in range(26):
            mid = (lower + upper) * .5
            reached = self.measure(directions * mid, rows) >= targets
            upper = torch.where(reached, mid, upper)
            lower = torch.where(reached, lower, mid)
        return torch.where(finite & found, upper, torch.nan)

    def closing_stop_angles(self, rows, directions, *, max_angle_deg=30.):
        """Closed-side zero-gap boundary, within float32 distance precision.

        Zero clearance occupies an interval, so inverting a zero target would
        incorrectly return angle zero. Invert the first representable working
        distance instead, using the same section/cap backend as live gaps.
        """
        targets = torch.full(rows.shape, torch.finfo(torch.float32).eps,
                             device=self.device, dtype=torch.float32)
        return self.angles_for_clearance(targets, rows, directions,
                                        max_angle_deg=max_angle_deg)
