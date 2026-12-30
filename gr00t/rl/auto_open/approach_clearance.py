"""Bounded extra body-clearance preference; hard acceptance stays unchanged."""
import torch
from gr00t.rl.robot_control.pose_collision import (
    rotate_z, LOCOMOTION_HORIZONTAL_CLEARANCE_M, LOCOMOTION_VERTICAL_CLEARANCE_M,
)
from gr00t.rl.robot_control.scene_collision import DistanceScene

CLEARANCE_TARGET_M = .10
CLEARANCE_FLOOR_M = LOCOMOTION_HORIZONTAL_CLEARANCE_M
CLEARANCE_SCORE_WEIGHT = .05
_RADII_M = (.0625, .075, .0875, .10)


def score_goal_clearance(request, admitted):
    """Score clipped horizontal clearance at a fixed vertical 2.5cm margin.

    Reuse the frozen non-arm default-leg envelope and full acceptance scene.
    Four nested Boolean distance queries give 1.25cm bins; failure terminates
    that pose's scoring. The 5cm floor saturates the penalty even for a goal
    failing the full scene at 5cm; the unchanged certificate rejects that goal.
    For certified goals this is a clearance lower bound capped at 10cm.
    These queries never admit or reject a task goal.
    """
    rows, goals = torch.where(admitted)
    lower = request.goals.new_full(admitted.shape, CLEARANCE_FLOOR_M)
    scene = DistanceScene(request.fullscene)
    batches = poses_queried = corner_points = 0
    for begin in range(0, len(rows), 512):
        owners, indices = rows[begin:begin+512], goals[begin:begin+512]
        poses = request.goals[owners, indices].float().double()
        boxes = rotate_z(request.checker.corners[owners].to(poses), poses[:, None, None, 2])
        boxes += torch.cat((poses[:, :2], request.checker.height[owners, None].to(poses)), -1)[:, None, None]
        active = torch.arange(len(owners), device=owners.device)
        for radius in _RADII_M:
            if not len(active):
                break
            query = boxes[active]
            clear = scene.clear(owners[active], query, poses.new_tensor([radius, radius, LOCOMOTION_VERTICAL_CLEARANCE_M])).all(-1)
            batches += 1; poses_queried += len(active); corner_points += query.numel() // 3
            active = active[clear]
            lower[owners[active], indices[active]] = radius
    request.goal_clearance_lower_m = lower
    request.goal_clearance_cost = ((CLEARANCE_TARGET_M-lower)/(CLEARANCE_TARGET_M-CLEARANCE_FLOOR_M)).clamp(0, 1).square()
    request.clearance_scoring_work = dict(query_batches=batches, poses=poses_queried, corner_points=corner_points,
                                         resolution_m=.0125, maximum_queries_per_pose=4)


def terminal_goal_clearance(request, owners, endpoints):
    """Reuse scored task endpoints after certification; no new geometry calls."""
    difference = request.goals[owners].to(endpoints) - endpoints[:, None]
    difference[..., 2] = torch.atan2(difference[..., 2].sin(), difference[..., 2].cos())
    index = difference.square().sum(-1).masked_fill(~request.goal_mask[owners], float('inf')).argmin(-1)
    return request.goal_clearance_cost[owners, index], request.goal_clearance_lower_m[owners, index]
