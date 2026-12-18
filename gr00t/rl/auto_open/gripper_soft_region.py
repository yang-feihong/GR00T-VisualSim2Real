"""Shared exterior gripper-volume objective for grasp and withdrawal paths."""
from copy import copy
from dataclasses import dataclass

import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate


RED_REGION_COST_WEIGHT = 1500.


def soft_scene(scene, panel_index, lever=None):
    """Keep the room/frame/handle while omitting the panel from soft costs."""
    result = copy(scene)
    result.mesh_groups = [(i, g) for i, g in scene.mesh_groups if i != panel_index]
    result.box_groups = [g for g in scene.box_groups if g[0] != panel_index]
    if lever is not None:
        from types import SimpleNamespace
        from gr00t.rl.robot_control.triangle_collision import TriangleCollision
        geometries = getattr(lever, '_ee_soft_target_geometries', None)
        if geometries is None:
            geometries = [TriangleCollision(mesh.points, mesh.device, indices=mesh.faces)
                          for mesh in lever.root_target_meshes]
            lever._ee_soft_target_geometries = geometries
        group = SimpleNamespace(geometries=geometries, scene_indices=lever.root_target_indices,
                                origins=lever.pose[:, :3], orientations=lever.pose[:, 3:7])
        result.mesh_groups = result.mesh_groups + [(-2, group)]
    result._outer_scene_mesh_bank = None
    return result


def red_region_penalty(gap, weights, volumes=None, reference_volume=None):
    """Integrate all occupied red cells, retaining a small worst-depth term.

    The disjoint cuboid atlas represents volume, not equally sized samples.
    A fixed atlas volume normalization prevents aperture or packing changes
    from diluting an existing overlap. Every active overlap contributes even
    when another location already has a deeper one. Nothing is an admission
    condition, and obstacle membership/atlas support are unchanged.
    """
    loss=(.001-gap).clamp_min(0).square()*weights
    if volumes is None:volumes=torch.ones_like(weights)
    if reference_volume is None:
        reference_volume=torch.where(weights>0,volumes,0.).sum(-1).clamp_min(1e-20)
    integral=(loss*volumes).sum(-1)/reference_volume
    return .95*integral+.05*loss.amax(-1)


def trajectory_red_cost(per_pose, lengths=None):
    """Exposure plus peak severity over actual published samples, not padding."""
    if lengths is None:return .5*(per_pose.mean(-1)+per_pose.amax(-1))
    active=torch.arange(per_pose.shape[-1],device=per_pose.device)[None]<lengths[:,None]
    values=torch.where(active,per_pose,0.)
    return .5*(values.sum(-1)/lengths.clamp_min(1)+values.amax(-1))


def select_red_routes(owners, scores, lengths, count):
    """Minimize soft red loss among already certified routes; duration breaks ties.

    Positive costs remain selectable, including when every route overlaps red.
    Durations cannot buy an arbitrarily larger red intrusion. Callers alone
    decide which candidates passed their unchanged hard certificates.
    """
    best=scores.new_full((count,),torch.inf)
    best.scatter_reduce_(0,owners,scores,reduce='amin',include_self=True)
    tied=(scores==best[owners])&torch.isfinite(scores)
    shortest=torch.full((count,),torch.iinfo(lengths.dtype).max,device=lengths.device,dtype=lengths.dtype)
    shortest.scatter_reduce_(0,owners,torch.where(tied,lengths,torch.iinfo(lengths.dtype).max),reduce='amin',include_self=True)
    tied &= lengths==shortest[owners]
    indices=torch.arange(len(scores),device=scores.device)
    selected=torch.full((count,),len(scores),device=scores.device,dtype=torch.long)
    selected.scatter_reduce_(0,owners,torch.where(tied,indices,len(scores)),reduce='amin',include_self=True)
    return selected


@dataclass
class _PreparedSoftRegion:
    query_scene: object
    local: torch.Tensor
    weights: torch.Tensor
    halves: torch.Tensor
    axes: list
    reference_volume: torch.Tensor
    integrate: bool

    def penalty(self, positions, orientations):
        with torch.no_grad():
            gap, normal, witness = self.query_scene.overlap(
                positions.detach(), orientations.detach(), self.local, self.halves, self.axes)
        # Preserve the grasp optimizer's witness-based derivative. Roadmap
        # scoring uses the identical values without enabling gradients.
        live = positions[:, :, None] + _quat_rotate(orientations[:, :, None], witness)
        gap = gap + (((live-live.detach())*normal).sum(-1)).to(gap)
        if not self.integrate:
            return ((.001-gap).clamp_min(0).square()*self.weights).amax(-1)
        return red_region_penalty(gap, self.weights, 8*self.halves.prod(-1), self.reference_volume)


class GripperSoftRegion:
    """The same registered 2cm exterior atlas and query at each jaw aperture."""
    def __init__(self, model, scene, rows, panel_index, *, lever=None, integrate=True):
        from .ee_red_box_cover import build_box_cover
        from .ee_red_boxes_gpu import PackedRedBoxScene
        self.cover = build_box_cover(model)
        self.integrate = integrate
        # Fixed across angles and selected active bins; the conservative atlas
        # geometry is untouched by this scalar normalization.
        self.reference_volume=(8*self.cover.halves.prod(-1)*(self.cover.weights>0)).sum(-1).amax().clamp_min(1e-20)
        self.scene = soft_scene(scene, panel_index, lever)
        self.rows = rows
        self.query_scene = PackedRedBoxScene(self.scene, rows)

    def select(self, owners):
        from .ee_red_boxes_gpu import PackedRedBoxScene
        result = copy(self)
        result.rows = self.rows[owners]
        result.query_scene = PackedRedBoxScene(self.scene, result.rows)
        return result

    def at_apertures(self, angles):
        """Prepare constant aperture bins once across local optimizer steps."""
        local, weights, halves = self.cover.select_boxes(angles)
        active = (weights > 0).reshape(-1, weights.shape[-1]).any(0)
        return _PreparedSoftRegion(self.query_scene, local[..., active, :].float(), weights[..., active].float(),
                                   halves[..., active, :], self.cover.local_axes, self.reference_volume, self.integrate)

    def penalty(self, positions, orientations, angles):
        return self.at_apertures(angles).penalty(positions, orientations)
