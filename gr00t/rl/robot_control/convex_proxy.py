"""Conservative low-vertex support hulls; topology is shared across owners."""
import itertools
import torch
from scipy.spatial import HalfspaceIntersection
from gr00t.rl.robot_control.convex_mesh_collision import ConvexParts


def support_directions(reference):
    return reference.new_tensor([v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)])


def outer_parts(parts, directions=None):
    """Return shared hull topology and per-owner vertices enclosing every input.

    Only immutable geometry construction uses SciPy. Normalized supports are
    maximized over owners, so reusing topology never drops an owner's shape.
    Runtime pose queries remain batched on the input device.
    """
    parts = [p[None] if p.ndim == 2 else p for p in parts]
    directions = support_directions(parts[0]) if directions is None else directions
    reference, coefficients, bounds = [], [], []
    for part in parts:
        low, high = part.amin(1), part.amax(1)
        span = (high-low).clamp_min(1e-12)
        normalized = (part-low[:, None])/span[:, None]
        # Preserve the single-request physical support directions exactly.
        dirs = directions*span[0]
        support = (normalized @ dirs.T).amax((0, 1))
        planes = torch.cat((dirs, -support[:, None]-1e-10), -1).cpu().numpy()
        interior = normalized.mean((0, 1)).cpu().numpy()
        vertices = part.new_tensor(HalfspaceIntersection(planes, interior).intersections)
        reference.append(low[0]+vertices*span[0])
        coefficients.append(vertices)
        bounds.append((low, span))
    spec = ConvexParts(reference)
    width = max(spec.vertex_sizes)
    result = parts[0].new_empty((len(parts[0]), len(parts), width, 3))
    for i, (coef, (low, span)) in enumerate(zip(coefficients, bounds)):
        # ConvexParts may remove redundant vertices; retain its registered order.
        coef = coef[spec.source_indices[i]]
        value = low[:, None]+coef[None]*span[:, None]
        result[:, i] = value[:, :1]
        result[:, i, :value.shape[1]] = value
    return spec, result
