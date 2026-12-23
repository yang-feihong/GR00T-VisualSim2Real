"""Whole gripper/red-union collisions with continuous endpoint allowances.

Only intersection booleans decide acceptance. No penetration allowance,
distance margin, measured-state contact inheritance, or soft-cost threshold.
"""
from copy import copy
import torch

from .gripper_soft_region import GripperSoftRegion, soft_scene
from .gripper_transit_geometry import GripperTransitGeometry
from .red_handle_acceptance import protected_samples


def scene_partitions(scene, lever=None):
    """Immutable scene-object partitions, never per-environment planning."""
    source = soft_scene(scene, None, lever)
    parts = []
    if source.room is not None:
        parts.append(('room', source.room, None))
    parts.extend(('mesh', g, index) for index, g in source.mesh_groups if g.geometries)
    parts.extend(('box', g, g[0]) for g in source.box_groups)
    result = []
    for kind, geometry, index in parts:
        subset = copy(source)
        subset.room = geometry if kind == 'room' else None
        subset.mesh_groups = [(index, geometry)] if kind == 'mesh' else []
        subset.box_groups = [geometry] if kind == 'box' else []
        subset._outer_scene_mesh_bank = None
        result.append((index, subset))
    return result


@torch.no_grad()
def collision_counts(model, scene, lever, rows, p, q, a, lengths, dt, *,
                     panel_index=None, release_handoff=None, prepared=None):
    """Count unexempt collisions against every external scene object."""
    if prepared is None:
        prepared = [(index, subset, GripperSoftRegion(model, subset, rows, None))
                    for index, subset in scene_partitions(scene, lever)]
    active = torch.arange(p.shape[1], device=p.device)[None] < lengths[:, None]
    finite = torch.isfinite(p).all(-1) & torch.isfinite(q).all(-1) & torch.isfinite(a)
    result = (~finite & active).sum(-1)
    batch = torch.arange(len(p), device=p.device)
    end = (lengths-1).clamp(0, p.shape[1]-1)
    for index, subset, red in prepared:
        body = GripperTransitGeometry(subset, rows, model, a)
        clear = body.clear_at_margin(p, q, 0., query_mask=active)
        gap = (red.distance_active(p,q,a,lengths) if hasattr(red,'distance_active')
               else red.distance(p,q,a))
        conflict = (~clear | (gap <= 0)) & active
        protected = protected_samples(lengths, p.shape[1], dt, conflict[:, 0],
                                      conflict[batch, end], conflicts=conflict)
        if release_handoff is not None and index == panel_index:
            # The panel may be ignored throughout the opening/Z prefix. This
            # never starts another one-second clock at the handoff.
            tick = torch.arange(p.shape[1], device=p.device)[None]
            protected &= tick > release_handoff[:, None]
        result += (conflict & protected).sum(-1)
        result += (~torch.isfinite(gap) & active).sum(-1)
    return result
