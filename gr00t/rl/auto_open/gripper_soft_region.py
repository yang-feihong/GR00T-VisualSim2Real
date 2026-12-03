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


def red_region_penalty(gap, weights):
    """Per-pose cost in m²; soft overlap never rejects a trajectory."""
    return ((.001-gap).clamp_min(0).square()*weights).amax(-1)


@dataclass
class _PreparedSoftRegion:
    query_scene: object
    local: torch.Tensor
    weights: torch.Tensor
    halves: torch.Tensor
    axes: list

    def penalty(self, positions, orientations):
        with torch.no_grad():
            gap, normal, witness = self.query_scene.overlap(
                positions.detach(), orientations.detach(), self.local, self.halves, self.axes)
        # Preserve the grasp optimizer's witness-based derivative. Roadmap
        # scoring uses the identical values without enabling gradients.
        live = positions[:, :, None] + _quat_rotate(orientations[:, :, None], witness)
        gap = gap + (((live-live.detach())*normal).sum(-1)).to(gap)
        return red_region_penalty(gap, self.weights)


class GripperSoftRegion:
    """The same registered 2cm exterior atlas and query at each jaw aperture."""
    def __init__(self, model, scene, rows, panel_index, *, lever=None):
        from .ee_red_box_cover import build_box_cover
        from .ee_red_boxes_gpu import PackedRedBoxScene
        self.cover = build_box_cover(model)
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
                                   halves[..., active, :], self.cover.local_axes)

    def penalty(self, positions, orientations, angles):
        return self.at_apertures(angles).penalty(positions, orientations)
