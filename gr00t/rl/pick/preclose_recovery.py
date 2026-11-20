"""End insertion and close when the target leaves the actual AF corridor."""
import torch
from gr00t.rl.pick.grasp_band import target_band, target_edges

from gr00t.rl.pick.reference_placement import fingertips_in_tool
from gr00t.rl.robot_control.planning_geometry import _quat_rotate

# Numerical tolerance only, not a displacement or grasp-width requirement.
GEOMETRY_EPS_M = 1e-6


class PrecloseRecoveryGuard:
    def __init__(self, count, device):
        self.ready = torch.zeros(count, device=device, dtype=torch.bool)
        self.steps = torch.zeros(count, device=device, dtype=torch.long)
        self.insertion_axis = torch.zeros(count, 3, device=device)
        self.fully_outside_corridor = torch.zeros_like(self.ready)
        self.points = self.mask = None

    def begin(self, rows, state, points, mask, planned_orientation, insertion_axis, target_topology=None):
        self.points, self.mask = points, mask
        self.edges = target_edges(points, mask) if target_topology is None else target_topology
        self.insertion_axis[rows] = insertion_axis.to(self.insertion_axis)
        self.ready[rows] = True
        self.steps[rows] = 0
        self.fully_outside_corridor[rows] = False

    def observe(self, rows, state, dt):
        if not len(rows):
            return self.ready[rows]
        # Work in the caller's task frame (height invariant for body tasks).
        # F and A are the actual material fingertips at the measured aperture.
        tips = fingertips_in_tool(state['gripper_aperture']).to(state['ee_pos'])
        tips = (_quat_rotate(state['ee_orn'][:, None], tips)
                + state['ee_pos'][:, None])
        fixed, moving = tips.unbind(1)
        direction = self.insertion_axis[rows].to(tips)
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        af = moving-fixed
        transverse = af-(af*direction).sum(-1, keepdim=True)*direction
        span = transverse.norm(dim=-1)
        side = transverse/span[:, None].clamp_min(1e-8)
        points = (_quat_rotate(state['object_state'][:, None, 3:7], self.points[rows])
                  + state['object_state'][:, None, :3]-fixed[:, None])
        mask = self.mask[rows]
        world = points+fixed[:, None]
        center = tips.mean(1)
        _, _, bounds = target_band(world, mask, center, direction, side,
                                  tuple(e[rows] for e in self.edges), state)
        bounds = bounds+((center-fixed)*side).sum(-1, keepdim=True)
        lower, upper = bounds.unbind(-1)
        self.fully_outside_corridor[rows] = ((upper < -GEOMETRY_EPS_M)
                                             | (lower > span+GEOMETRY_EPS_M))
        valid = (self.ready[rows] & mask.any(-1) & (span > GEOMETRY_EPS_M)
                 & torch.isfinite(lower) & torch.isfinite(upper))
        stop = valid & self.fully_outside_corridor[rows]
        self.steps[rows] = torch.where(stop, self.steps[rows]+1, 0)
        return stop
