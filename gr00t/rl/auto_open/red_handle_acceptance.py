"""Target-handle/red-volume admission, separate from all external obstacles."""
import torch

RED_HANDLE_EXEMPTION_S = 1.0


def protected_samples(lengths, width, dt, start_conflict, end_conflict, *, conflicts=None):
    """Only uninterrupted contact connected to an actual endpoint is exempt."""
    if dt <= 0:
        raise ValueError('Positive timestep required')
    tick = torch.arange(width, device=lengths.device)[None]
    remaining = lengths[:, None]-1-tick
    initial = start_conflict[:, None] & (tick*dt < RED_HANDLE_EXEMPTION_S-1e-9)
    terminal = end_conflict[:, None] & (remaining*dt < RED_HANDLE_EXEMPTION_S-1e-9)
    if conflicts is not None:
        active = tick < lengths[:, None]
        separated = active & ~conflicts
        initial &= ~separated.cummax(-1).values
        terminal &= ~separated.flip(-1).cummax(-1).values.flip(-1)
    return (tick < lengths[:, None]) & ~initial & ~terminal


def target_region(model, scene, lever, rows):
    from .gripper_soft_region import GripperSoftRegion, soft_scene
    # The selected target surfaces also exist when the grasp scene deliberately
    # omits its handle. Do not include any room, panel, frame or other body.
    target = soft_scene(scene, None, lever)
    target.mesh_groups = [(i, g) for i, g in target.mesh_groups if i == -2]
    target.box_groups = []
    target.room = None
    target._outer_scene_mesh_bank = None
    return GripperSoftRegion(model, target, rows, None)


@torch.no_grad()
def region_rejection_counts(region, p, q, a, lengths, dt, *, body_clear=None):
    from .gripper_soft_region import MAX_RED_QUERY_CELLS
    result = torch.zeros_like(lengths)
    if not len(p):
        return result
    # Bound pose x cuboid workspaces before gathering sparse time/owner pairs.
    batch_size = max(1, MAX_RED_QUERY_CELLS//region.cover.points.shape[-2])
    batch = torch.arange(len(p), device=p.device)
    end = (lengths-1).clamp(0, p.shape[1]-1)
    active = torch.arange(p.shape[1], device=p.device)[None] < lengths[:, None]
    conflicts = torch.zeros_like(active)
    finite = torch.isfinite(p).all(-1) & torch.isfinite(q).all(-1) & torch.isfinite(a)
    owner, sample = torch.where(active)
    for begin in range(0, len(owner), batch_size):
        oi, si = owner[begin:begin+batch_size], sample[begin:begin+batch_size]
        pp, qq, aa = p[oi, si, None], q[oi, si, None], a[oi, si, None]
        gap = region.select(oi).distance(pp, qq, aa)[:, 0]
        conflicts[oi, si] = gap <= 0
        finite[oi, si] &= torch.isfinite(gap)
    if body_clear is not None:
        conflicts |= ~body_clear & active
    protected = protected_samples(lengths, p.shape[1], dt, conflicts[:, 0],
                                  conflicts[batch, end], conflicts=conflicts)
    return ((conflicts & protected) | (~finite & active)).sum(-1)


@torch.no_grad()
def red_handle_rejection_counts(guide, p, q, a, lengths, *, owners):
    region = getattr(guide, '_red_handle_region', None)
    if region is None:
        region = target_region(guide.model, guide.scene, guide.lever, guide.rows)
        guide._red_handle_region = region
    from .gripper_transit_geometry import GripperTransitGeometry
    from copy import copy
    scene = copy(region.scene)
    # Original-mesh jaw solids and the registered red volume share one contact
    # history. There is no metric penetration tolerance or clearance threshold.
    body = GripperTransitGeometry(scene, guide.rows[owners], guide.model, a)
    active = torch.arange(p.shape[1], device=p.device)[None] < lengths[:, None]
    body_clear = body.clear_at_margin(p, q, 0., query_mask=active)
    return region_rejection_counts(region.select(owners), p, q, a, lengths, guide.dt,
                                   body_clear=body_clear)
