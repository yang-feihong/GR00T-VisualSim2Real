"""GPU-batched, speed-bounded planar pose trajectories for locomotion."""



import torch

from gr00t.rl.robot_control.precision import planning_precision




@planning_precision
def panel_station_waypoints(start, line_origin, forward, finish_xy, finish_yaw):
    """One continuous lateral-then-forward route, with no intermediate acceptance."""
    longitudinal = ((start[:, :2] - line_origin) * forward).sum(-1)
    aligned = line_origin + longitudinal[:, None] * forward
    return torch.stack(
        (torch.cat((aligned, finish_yaw[:, None]), -1),
         torch.cat((finish_xy, finish_yaw[:, None]), -1)),
        dim=1,
    )
