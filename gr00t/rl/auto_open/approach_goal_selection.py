"""Allocate the existing three approach goals before the single joint solve."""
import torch

from .approach_clearance import CLEARANCE_SCORE_WEIGHT
from .approach_gaze import BASE_FACING_WEIGHT

# Keep the previous .25 clearance tradeoff in the coverage slot while also
# applying the same facing/clearance ratio as the certified-path ranking.
COVERAGE_PREFERENCE_SCALE = 5.


def goal_order(goals, available, *, start=None, facing_yaw=None, clearance_cost=None, handle_position=None):
    """Keep a task anchor, a soft-preference choice, then spatial coverage.

    Only reorder admitted goals: preferences never introduce a hard rejection.
    Stable ties retain the original task order. Padded rows remain permutations
    even when fewer than three valid goals exist.
    """
    rows, width = available.shape
    order = torch.arange(width, device=goals.device)[None].expand(rows, -1).clone()
    if width <= 2:
        return order
    preference = goals.new_zeros(available.shape)
    if facing_yaw is not None:
        preference += BASE_FACING_WEIGHT * (1 - (goals[..., 2] - facing_yaw[:, None].to(goals)).cos())
    if handle_position is not None:
        from .approach_handle_facing import handle_facing_cost,HANDLE_FACING_WEIGHT
        preference += HANDLE_FACING_WEIGHT * handle_facing_cost(goals,handle_position[:,None])
    if clearance_cost is not None:
        preference += CLEARANCE_SCORE_WEIGHT * clearance_cost.to(goals)

    owners = torch.arange(rows, device=goals.device)
    if start is not None:
        # Preserve a short task route, not blindly the first admitted pose.
        # Use the planner's existing 0.25m/s and 0.4rad/s body speed limits.
        delta = goals[:, :2] - start[:, None].to(goals)
        yaw = torch.atan2(delta[..., 2].sin(), delta[..., 2].cos()).abs()
        duration = torch.maximum(delta[..., :2].norm(dim=-1) / .25, yaw / .4)
        anchor = duration.masked_fill(~available[:, :2], float('inf')).argmin(1)
        order[:, 0] = anchor
        order[owners, anchor] = 0
    costs = preference.gather(1, order).masked_fill(~available.gather(1, order), float('inf'))
    costs[:, 0] = float('inf')
    choice = costs.argmin(1)
    choice = torch.where(available.sum(1) > 1, choice, 1)
    previous = order[:, 1].clone()
    order[:, 1] = order[owners, choice]
    order[owners, choice] = previous
    bank = goals.gather(1, order[..., None].expand(-1, -1, 3))
    mask = available.gather(1, order)
    distance = None
    for anchor in (0, 1):
        delta = bank - bank[:, anchor:anchor+1]
        yaw = torch.atan2(delta[..., 2:].sin(), delta[..., 2:].cos())
        normalized = torch.cat((delta[..., :2] / .5, yaw / .5), -1)
        squared = normalized.square().sum(-1)
        distance = squared if distance is None else torch.minimum(distance, squared)
    distance -= COVERAGE_PREFERENCE_SCALE * preference.gather(1, order)
    distance.masked_fill_(~mask, -torch.inf)
    distance[:, :2] = -torch.inf
    choice = distance.argmax(1)
    choice = torch.where(mask.sum(1) > 2, choice, 2)
    previous = order[:, 2].clone()
    order[:, 2] = order[owners, choice]
    order[owners, choice] = previous
    return order
