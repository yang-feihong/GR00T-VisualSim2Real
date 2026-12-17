"""Fixed-scene distance queries for joint-mode arm arrival certification."""
import torch
from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
from gr00t.rl.robot_control.planning_geometry import _quat_rotate


class JointArrivalScene:
    def __init__(self, scene):
        self.scene = scene

    def clear(self, rows, corners, margin):
        s = self.scene
        result = torch.ones(corners.shape[:-2], device=corners.device, dtype=torch.bool)
        if s.room is not None:
            result &= s.room.clear_distance_margin(rows, corners, margin)
        for index, group in s.mesh_groups:
            if group.geometries:
                selected = torch.where(~s.moving_with_panel[rows, index])[0]
                if len(selected):
                    result[selected] &= group.clear_distance_margin(rows[selected], corners[selected], margin)
        for index, center, axes, half in s.box_groups:
            pose = s.body[:, index, :7]
            world = pose[:, None, :3]+_quat_rotate(pose[:, None, 3:7], center)
            rotation = _quat_rotate(pose[:, None, None, 3:7], axes.transpose(-1,-2)).transpose(-1,-2)
            clear = BoxSceneCollision(world, rotation, half).clear_distance_margin(rows, corners, margin)
            result &= clear | s.moving_with_panel[rows, index, None]
        return result

    def clear_pairs(self, rows, corners, margin):
        """The same distance gates, retaining each robot/obstacle identity."""
        from gr00t.rl.robot_control.scene_collision import paired_scene_clear
        s = self.scene
        strict = torch.ones(corners.shape[:-2], device=corners.device, dtype=torch.bool)
        parts = []
        def append(component, excluded=None):
            pairs, required = paired_scene_clear(component, rows, corners, margin,
                                                 distance_margin=True)
            if excluded is not None:
                pairs = pairs | excluded[:, None, None]
                required = required | excluded[:, None]
            parts.append(pairs)
            strict.logical_and_(required)
        if s.room is not None:
            append(s.room)
        for index, group in s.mesh_groups:
            if group.geometries:
                append(group, s.moving_with_panel[rows, index])
        for index, center, axes, half in s.box_groups:
            pose = s.body[:, index, :7]
            world = pose[:, None, :3]+_quat_rotate(pose[:, None, 3:7], center)
            rotation = _quat_rotate(pose[:, None, None, 3:7], axes.transpose(-1,-2)).transpose(-1,-2)
            append(BoxSceneCollision(world, rotation, half), s.moving_with_panel[rows, index])
        pairs = torch.cat(parts, -1) if parts else strict.new_ones((*strict.shape, 0))
        return pairs, strict
