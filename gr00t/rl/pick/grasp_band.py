"""Shared continuous target grasp band for side clearance and AF containment.

Passive geometry keeps the input precision. Hull topology is prepared once at
stage setup; runtime clipping is entirely on device, including cut-edge points.
"""
from functools import lru_cache
import itertools
import numpy as np
import torch

GRASP_BAND_DEPTH_M = .02
TIP_SUPPORT_DISTANCE_M = .006


@lru_cache(maxsize=512)
def _edges(shape, data):
    from scipy.spatial import ConvexHull, QhullError
    points = np.frombuffer(data, dtype=np.float64).reshape(shape)
    try:
        faces = ConvexHull(points).simplices
        pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        return np.unique(np.sort(pairs, axis=1), axis=0)
    except QhullError:
        # Degenerate fixtures/flat assets: all chords remain in the convex hull
        # and include every true edge, so their extrema are still exact.
        return np.array(list(itertools.combinations(range(len(points)), 2)), dtype=np.int64).reshape(-1, 2)


def target_edges(points, mask):
    """Prepare padded hull edge indices from immutable local asset vertices."""
    arrays = points.detach().cpu().double().numpy()
    masks = mask.detach().cpu().numpy()
    edges = []
    for cloud, valid in zip(arrays, masks):
        ids = np.flatnonzero(valid)
        vertices = np.ascontiguousarray(cloud[valid])
        edges.append(ids[_edges(vertices.shape, vertices.tobytes())] if len(ids) else np.empty((0, 2), dtype=np.int64))
    width = max((len(e) for e in edges), default=0)
    indices = torch.zeros(len(edges), width, 2, dtype=torch.long, device=points.device)
    present = torch.zeros(len(edges), width, dtype=torch.bool, device=points.device)
    for row, edge in enumerate(edges):
        indices[row, :len(edge)] = torch.as_tensor(edge, device=points.device)
        present[row, :len(edge)] = True
    return indices, present


def target_band(world, mask, origin, axis, side, edges, state):
    """Axial interval and transverse extrema of the clipped convex projection.

    Start at the target entry end; stop after 20 mm or at the top-grasp support
    margin. This clips geometry for measurement only, never moves a candidate.
    """
    delta = world-origin[:, None]
    axial = (delta*axis[:, None]).sum(-1)
    lateral = (delta*side[:, None]).sum(-1)
    low = axial.masked_fill(~mask, torch.inf).amin(-1)
    high = torch.minimum(axial.masked_fill(~mask, -torch.inf).amax(-1), low+GRASP_BAND_DEPTH_M)
    normal = state.get('support_normal_world', origin.new_tensor([0., 0., 1.]).expand_as(origin))
    support_z = state.get('support_z', world[..., 2].masked_fill(~mask, torch.inf).amin(-1))
    point = state.get('support_point_world', torch.cat((origin[:, :2], support_z[:, None]), -1))
    denominator = (axis*normal).sum(-1)
    limit = (TIP_SUPPORT_DISTANCE_M-((origin-point)*normal).sum(-1))/denominator.clamp_max(-1e-8)
    top = (axis[:, 2] < -.7) & (denominator < -1e-8)
    high = torch.maximum(low, torch.where(top, torch.minimum(high, limit), high))
    inside = mask & (axial <= high[:, None])
    lower = lateral.masked_fill(~inside, torch.inf).amin(-1)
    upper = lateral.masked_fill(~inside, -torch.inf).amax(-1)
    indices, present = edges
    a, b = indices.unbind(-1)
    x0, x1 = axial.gather(1, a), axial.gather(1, b)
    y0, y1 = lateral.gather(1, a), lateral.gather(1, b)
    crossing = present & ((x0 < high[:, None]) != (x1 < high[:, None])) & (x0 != x1)
    denominator = torch.where(crossing, x1-x0, torch.ones_like(x0))
    cut = y0+(high[:, None]-x0)/denominator*(y1-y0)
    lower = torch.minimum(lower, cut.masked_fill(~crossing, torch.inf).amin(-1)) if cut.shape[1] else lower
    upper = torch.maximum(upper, cut.masked_fill(~crossing, -torch.inf).amax(-1)) if cut.shape[1] else upper
    return low, high, torch.stack((lower, upper), -1)
