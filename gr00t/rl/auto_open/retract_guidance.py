"""AF opening-normal proposals and a soft departure prior for shared stow.

The prior never certifies motion. Original mesh, IK, timing and closing gates
remain in the EE planner and final publication path.
"""
import math

import torch

from gr00t.rl.robot_control.planning_geometry import _quat_rotate as rotate
from gr00t.rl.robot_control.motion_math import _quat_multiply, _axis_angle_quat
from gr00t.rl.robot_control.ee_pose_nodes import sample_pose_nodes


def af_retreat_axis(tips, orientation):
    """Side-plane normal to actual F/A tips; sign points toward the wrist.

    Tool +X points toward the fingertips and tool Y is the jaw joint axis.
    F/A's small out-of-plane material-point offset cannot tilt this side plane.
    """
    af = tips[..., 1, :] - tips[..., 0, :]
    normal = torch.stack((-af[..., 2], torch.zeros_like(af[..., 0]), af[..., 0]), -1)
    normal = torch.where((normal[..., :1] > 0), -normal, normal)
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return rotate(orientation, normal)


class RetractGuidance:
    """Batched geometric prior, with alternate directions and wrist attitudes."""
    def __init__(self, state, measured_aperture):
        from gr00t.rl.pick.reference_placement import fingertips_in_tool
        # Auto-open uses negative opening angles; the shared pick landmark
        # function uses positive aperture. Reuse its F/A material definitions.
        tips = fingertips_in_tool(-measured_aperture).to(state['ee_pos'])
        self.start = state['ee_pos']
        self.orientation = state['ee_orn']
        self.axis = af_retreat_axis(tips, self.orientation)
        local_af = tips[:, 1] - tips[:, 0]
        local_af[:, 1] = 0
        local_af /= local_af.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        self.transverse = rotate(self.orientation, local_af)
        self.side = rotate(self.orientation, tips.new_tensor([0., 1., 0.]))

    def sample_nodes(self, state, end, end_q, limits):
        positions, orientations = sample_pose_nodes(state, end, end_q, limits)
        # Preserve every general FK proposal. Add a small cone around the AF
        # prior, rather than imposing an obligatory prefix or escape waypoint.
        offsets = end.new_tensor([-35., -20., 0., 20., 35.]) * math.pi / 180
        directions = self.axis[:, None] + offsets.tan()[None, :, None] * self.transverse[:, None]
        sideways = end.new_tensor([-20., 20.]) * math.pi / 180
        directions = torch.cat((directions, self.axis[:, None] +
            sideways.tan()[None, :, None] * self.side[:, None]), 1)
        directions /= directions.norm(dim=-1, keepdim=True)
        distances = end.new_tensor([.04, .07, .10])
        proposed = self.start[:, None, None] + directions[:, :, None] * distances[None, None, :, None]
        proposed = proposed.flatten(1, 2)
        quats = self.orientation[:, None].expand(-1, proposed.shape[1], -1)
        # Two nonzero wrist attitudes are alternatives, not a forced hold.
        tilt = end.new_tensor([-.15, .15])
        turn = _axis_angle_quat(end.new_tensor([0., 1., 0.]).expand(2, -1), tilt)
        tilted = _quat_multiply(self.orientation[:, None], turn[None])
        pp = self.start[:, None] + .07 * self.axis[:, None].expand(-1, 2, -1)
        return (torch.cat((positions, proposed, pp), 1),
                torch.cat((orientations, quats, tilted), 1))

    def penalty(self, owners, positions, orientations, gap):
        """Prefer rearward departure and quiet wrist only while near the handle."""
        delta = positions - self.start[owners, None]
        distance = delta.norm(dim=-1)
        cosine = (delta * self.axis[owners, None]).sum(-1) / distance.clamp_min(1e-9)
        cosine = torch.where(distance > 1e-7, cosine.clamp(-1, 1), 1.)
        angle = 2 * (orientations * self.orientation[owners, None]).sum(-1).abs().clamp_max(1).acos()
        proximity = ((.03 - gap.clamp_min(0)).clamp_min(0) / .03).square()
        neighborhood = (1 - distance / .12).clamp_min(0)
        return proximity * neighborhood * (24 * (1 - cosine).square() +
                                           4 * (angle / .35).square().clamp_max(4))
