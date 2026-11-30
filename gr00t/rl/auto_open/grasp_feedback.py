"""Single inner-pad contact takes over world Z only; the plan clock is unchanged."""
import torch
from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.motion_math import _quat_conjugate


class GraspHeightFeedback:
    def __init__(self, count, device):
        # 0: nominal trajectory, 1: fixed-side height, 2: moving material point.
        self.side = torch.zeros(count, device=device, dtype=torch.long)
        self.height = torch.zeros(count, device=device, dtype=torch.float64)
        self.command_height = torch.zeros_like(self.height)
        self.moving_point = torch.zeros(count, 3, device=device, dtype=torch.float64)

    def begin(self, rows):
        self.side[rows] = 0
        self.height[rows] = 0.
        self.moving_point[rows] = 0.
        self.command_height[rows] = 0.

    def apply(self, rows, state, position, orientation, present, points, model):
        measured = state['ee_pos'][rows].double()
        measured_q = state['ee_orn'][rows].double()
        actual = state['gripper_position'][rows, 0].double()
        # Only the first single inner-pad contact establishes a height reference.
        inner_present = torch.zeros_like(present)
        candidates = torch.where(present.any(-1))[0]
        if len(candidates):
            selected = rows[candidates]
            contacts = points[candidates].double()
            local = rotate(_quat_conjugate(measured_q[candidates])[:, None],
                           torch.nan_to_num(contacts) - measured[candidates, None])
            moving_q = model.moving_pose(actual[candidates])
            moving_local = rotate(_quat_conjugate(moving_q), local[:, 1] - model.pivot)
            _, fixed_normal = model.fixed.query(local[:, 0])
            _, moving_normal = model.moving.query(moving_local)
            moving_normal = rotate(moving_q, moving_normal)
            fixed_center = model.fixed_triangles.reshape(-1, 3).mean(0)
            moving_center = rotate(moving_q, model.moving_triangles.reshape(-1, 3).mean(0)) + model.pivot
            inward = moving_center - fixed_center
            fixed_inner = (present[candidates, 0]
                           & ((fixed_normal*inward).sum(-1) > 0)
                           & torch.isfinite(contacts[:, 0]).all(-1))
            moving_inner = (present[candidates, 1]
                            & ((moving_normal*inward).sum(-1) < 0)
                            & torch.isfinite(contacts[:, 1]).all(-1))
            inner_present[candidates, 0] = fixed_inner
            inner_present[candidates, 1] = moving_inner
            inner = (fixed_inner ^ moving_inner) & (self.side[selected] == 0)
            is_fixed = fixed_inner
            point = torch.where(is_fixed[:, None], contacts[:, 0], contacts[:, 1])
            owners = selected[inner]
            self.side[owners] = torch.where(is_fixed[inner], 1, 2)
            self.height[owners] = torch.where(is_fixed[inner], measured[candidates[inner], 2],
                                              point[inner, 2])
            self.moving_point[owners] = moving_local[inner]
            self.command_height[owners] = self.height[owners]
        # Keep nominal XY/orientation/aperture. Moving-side Z follows the actual
        # jaw angle, keeping the latched material point at its measured height.
        target = position.double().clone()
        side = self.side[rows]
        moving_offset = rotate(orientation.double(),
            rotate(model.moving_pose(actual), self.moving_point[rows]) + model.pivot)
        height = torch.where(side == 1, self.height[rows],
                             self.height[rows] - moving_offset[:, 2])
        # Loss of the latched side freezes the last published world height.
        # Neither nominal Z nor continued jaw motion can alter it while lost.
        contact = torch.where(side == 1, inner_present[:, 0], inner_present[:, 1])
        update = (side != 0) & contact
        self.command_height[rows] = torch.where(update, height, self.command_height[rows])
        target[:, 2] = torch.where(side != 0, self.command_height[rows], target[:, 2])
        return target
