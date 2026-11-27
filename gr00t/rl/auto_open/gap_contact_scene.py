"""Selected gap action: shared 3mm panel and hardware clearance."""
import torch
from gr00t.rl.auto_open.gripper_route_geometry import GripperRouteGeometry
from gr00t.rl.robot_control.insertion_math import quat_rotate


class GapContactScene:
    def __init__(self, source, hinge, panel_index, *, include_panel=True):
        self.source, self.hinge, self.panel_index = source, hinge, panel_index
        self.include_panel = include_panel

    def panel_clear_with_margin(self, rows, corners):
        return self.source.panel_clear(rows,corners,corners.new_full((3,),.003-1e-7),self.panel_index)

    def select_parts(self, parts):
        return type(self)(self.source.select_parts(parts), self.hinge,
                          self.panel_index, include_panel=self.include_panel)

    def clearance_query(self, rows, corners, maximum_distance):
        query = self.source.clearance_query(rows,corners,maximum_distance,
            panel_index=self.panel_index,hinge=self.hinge[rows].to(corners),
            delta=corners.new_zeros(len(rows)))
        panel = self.panel_clear_with_margin(rows,corners) if self.include_panel else None
        def evaluate(margin):
            result = query(margin)
            return result if panel is None else result & panel
        return evaluate

    def clear_pairs(self, rows, corners, margin):
        pairs, strict = self.source.clear_pairs_at_panel_angle(rows, corners, margin,
            self.hinge[rows].to(corners), corners.new_zeros(len(rows)), self.panel_index)
        if self.include_panel:
            strict = strict & self.panel_clear_with_margin(rows, corners)
        return pairs, strict

    def clear(self, rows, corners, margin):
        pairs, strict = self.clear_pairs(rows, corners, margin)
        return strict & pairs.all(-1)


class GapContactRouteGeometry(GripperRouteGeometry):
    """Inflate against other obstacles; apply the same 3mm panel padding once.

    The shared roadmap inflates the hand itself when measuring clearance.
    Therefore changing only the scene's margin is insufficient: the panel must
    be tested separately from original corners, with one shared 3mm padding.
    """
    def __init__(self, contact_scene, rows, centers, axes, halves):
        self.contact_scene = contact_scene
        other = GapContactScene(contact_scene.source, contact_scene.hinge,
                                contact_scene.panel_index, include_panel=False)
        super().__init__(other, rows, centers, axes, halves)

    def select(self, owners):
        result=type(self)(self.contact_scene,self.rows[owners],self.centers[owners],self.axes[owners],self.halves[owners])
        if hasattr(self,'original_parts'):result.original_parts=tuple(v[owners] for v in self.original_parts)
        if hasattr(self,'mesh_spec'):result.mesh_spec=self.mesh_spec
        if hasattr(self,'mesh_coefficients'):result.mesh_coefficients=self.mesh_coefficients[owners]
        if hasattr(self,'depth_local'):result.depth_local=self.depth_local[owners]
        return result

    def clearance(self, positions, orientations, maximum_distance, query_mask):
        result = super().clearance(positions, orientations, maximum_distance, query_mask)
        active = (torch.ones(positions.shape[:-1], device=positions.device, dtype=torch.bool)
                  if query_mask is None else query_mask)
        owner, sample = torch.where(active)
        if len(owner):
            p, q = positions[owner, sample], orientations[owner, sample]
            signs = p.new_tensor([[x,y,z]for x in (-1,1)for y in (-1,1)for z in (-1,1)])
            local = self.centers[owner,:,None]+torch.einsum('njac,njka->njkc',
                self.axes[owner], signs[None,None]*self.halves[owner,:,None])
            corners = p[:,None,None]+quat_rotate(q[:,None,None],local)
            clear = self.contact_scene.panel_clear_with_margin(self.rows[owner],corners).all(-1)
            result[owner,sample] = result[owner,sample].masked_fill(~clear, -torch.inf)
        return result
