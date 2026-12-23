"""In-place release constraints on the existing joint trajectory variables."""
import torch


def departure_checks(scene, nonhandle, panel_index=None, handoff=None):
    """Original predicates, with only panel observations masked at release."""
    if handoff is None:
        return ((scene,0.,None),(nonhandle,.003,None))
    from copy import copy
    def partition(source, panel):
        result=copy(source)
        result.mesh_groups=[(i,g)for i,g in source.mesh_groups if (i==panel_index)==panel]
        result.box_groups=[item for item in source.box_groups if (item[0]==panel_index)==panel]
        if panel:result.room=None
        result._outer_scene_mesh_bank=None
        return result
    return ((partition(scene,False),0.,None),
            (partition(nonhandle,False),.003,None),
            (partition(scene,True),0.,handoff),
            (partition(nonhandle,True),.003,handoff))


def release_departure_sample(p, q, length):
    """Last in-place sample before actual XY/attitude motion; Z stays free.

    Observe the optimized published curve without projecting it or prescribing
    a release index, duration, aperture peak, or outgoing interpolation.
    """
    tick = torch.arange(p.shape[1], device=p.device)[None]
    moved_xy = (p[..., :2] != p[:, :1, :2]).any(-1)
    moved_q = torch.minimum((q-q[:, :1]).norm(dim=-1),
                            (q+q[:, :1]).norm(dim=-1)) > 1e-7
    departing = (moved_xy | moved_q) & (tick < length[:, None])
    first = torch.where(departing, tick, length[:, None]).amin(-1)
    return (first-1).clamp_min(0)


@torch.no_grad()
def release_constraint_counts(guide, p, q, a, length, *, owners):
    """Hard in-place departure/contact requirements on published samples."""
    from .gripper_transit_geometry import GripperTransitGeometry
    handoff = guide.release_phase_samples[owners].clamp(0, p.shape[1]-1)
    tick = torch.arange(p.shape[1], device=p.device)[None]
    prefix = (tick <= handoff[:, None]) & (tick < length[:, None])
    xy = (p[..., :2] != p[:, :1, :2]).any(-1)
    attitude = torch.minimum((q-q[:, :1]).norm(dim=-1),
                              (q+q[:, :1]).norm(dim=-1)) > 1e-7
    result = ((xy | attitude) & prefix).sum(-1)
    # The user specifies contact-free transit in both time directions. The
    # same target physical solids AND registered red region are checked after
    # the outward handoff (before the inward handoff for a reversed grasp).
    # This phase requirement has no endpoint-contact exemption.
    from copy import copy
    from .gripper_soft_region import soft_scene,GripperSoftRegion
    scene=copy(soft_scene(guide.scene,None,guide.lever))
    handle=guide.lever.handle_body_index
    scene.room=None
    scene.mesh_groups=[(i,g)for i,g in scene.mesh_groups if i in (handle,-2)]
    scene.box_groups=[item for item in scene.box_groups if item[0]==handle]
    scene._outer_scene_mesh_bank=None
    transit=(tick>=handoff[:,None])&(tick<length[:,None])
    target=GripperTransitGeometry(scene,guide.rows[owners],guide.model,a)
    clear=target.clear_at_margin(p,q,0.,query_mask=transit)
    region=GripperSoftRegion(guide.model,scene,guide.rows[owners],None)
    gap=region.distance_active(p,q,a,length)
    result+=((~clear|(gap<=0))&transit).sum(-1)
    result += (guide.release_phase_samples[owners] >= length)
    return result
