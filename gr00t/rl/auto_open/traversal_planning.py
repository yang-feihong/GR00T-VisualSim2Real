"""Shared offline/runtime post-door goals and passive base navigation."""

import math
import torch

from gr00t.rl.robot_control.pose_collision import (
    rotate_z, plan_pose_routes, search_pose_routes, route_is_clear,
)
from gr00t.rl.robot_control.tensor_random import episode_uniform
from gr00t.rl.robot_control.precision import command_tensor, planning_precision

EXIT_GOAL_CLEARANCE_M = .10


class SupportedScene:
    """Use the same native foot-support predicate for goals and route samples."""
    def __init__(self, scene, support, foot_mask, *, distance_margin=False):
        self.scene, self.support, self.foot_mask = scene, support, foot_mask
        self.distance_margin = distance_margin

    def clear(self, rows, corners, margin):
        if self.distance_margin:
            pairs, strict = self.clear_pairs(rows, corners, margin)
            return strict & pairs.all(-1)
        result = self.scene.clear(rows, corners, margin)
        result[:, 0] &= self.support(rows, corners[:, self.foot_mask])
        return result

    def clear_pairs(self, rows, corners, margin):
        # Preserve collider identities through the support adapter so the
        # shared real-start departure rule can recognize inherited contacts.
        if hasattr(self.scene, 'clear_pairs'):
            from gr00t.rl.robot_control.scene_collision import BoxSceneCollision
            if self.distance_margin and isinstance(self.scene, BoxSceneCollision):
                result = self.scene.clear_distance_margin(rows, corners, margin, return_pairs=True)
            else:
                result = (self.scene.clear_pairs(rows, corners, margin, distance_margin=True)
                          if self.distance_margin else self.scene.clear_pairs(rows, corners, margin))
            if isinstance(result, tuple):
                pairs, strict = result
            else:
                pairs, strict = result, result.new_ones(result.shape[:2])
        else:
            strict = self.scene.clear(rows, corners, margin)
            pairs = strict.new_ones((*strict.shape, 0))
        strict[:, 0] &= self.support(rows, corners[:, self.foot_mask])
        return pairs, strict


def crossing_clearance(corners_world, plane_origin, forward):
    """Signed clearance of the last point of the entire collision envelope."""
    return ((corners_world[..., :2] - plane_origin[:, None, None, :2])
            * forward[:, None, None, :2]).sum(-1).amin((-1, -2))


@planning_precision
def traversal_candidates(local_corners, plane_origin, forward, away_sign,
                         *, lateral_offset=None):
    """Straight goals first; paired left/right turns have identical search budgets.

    Every goal clears the doorway plane by 10cm with the precise middle preset,
    including the arm, gripper and feet. Turning never assumes a fixed rear X.
    """
    specs = [(extra, 0., 0.) for extra in (0., .15, .30, .50, .80, 1.2, 1.8)]
    sides = [0] * len(specs)
    for side in (1, -1):
        for lateral, angle in ((.25, 15), (.5, 30), (.75, 45), (1., 60), (1.5, 75)):
            for extra in (0., .2, .5, .8):
                specs.append((extra, side*lateral, side*math.radians(angle)))
                sides.append(side)
    parameters = local_corners.new_tensor(specs)
    yaw = torch.atan2(forward[:, 1], forward[:, 0])[:, None] + parameters[None, :, 2]
    rotated = rotate_z(local_corners[:, None].expand(-1, yaw.shape[1], -1, -1, -1), yaw[:, :, None, None])
    rear = (rotated[..., :2] * forward[:, None, None, None, :2]).sum(-1).amin((-1, -2))
    # Reserve 1mm for publication to command precision at translated env origins.
    depth = EXIT_GOAL_CLEARANCE_M + .001 - rear + parameters[None, :, 0]
    tangent = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    offset = torch.zeros_like(away_sign) if lateral_offset is None else lateral_offset
    lateral = parameters[None, :, 1] + offset[:, None]
    xy = (plane_origin[:, None, :2] + depth[..., None]*forward[:, None, :2]
          + lateral[..., None]*tangent[:, None])
    return torch.cat((xy, yaw[..., None]), -1), torch.tensor(sides, device=yaw.device)


def choose_traversal_goal(feasible, sides, away_sign, pull, seeds):
    """Prefer straight; randomize only a pull door's two feasible turn sides."""
    straight = feasible & (sides == 0)[None]
    left = feasible & (sides == 1)[None]
    right = feasible & (sides == -1)[None]
    left_ok, right_ok = left.any(-1), right.any(-1)
    random_left = episode_uniform(seeds, 0x45584954, 1, lanes=1)[:, 0, 0] < .5
    pull_side = torch.where(left_ok & right_ok, random_left, left_ok)
    selected_side = torch.where(pull, torch.where(pull_side, 1, -1), away_sign.long())
    turning = feasible & (sides[None] == selected_side[:, None])
    allowed = torch.where(straight.any(-1)[:, None], straight, turning)
    return allowed.long().argmax(-1), allowed.any(-1)


class _PassageSide:
    """Keep push navigation on the permitted side after crossing the plane."""
    def __init__(self, source, rows, origin, forward, away, pull, offset):
        self.source = source
        self.lookup = torch.zeros(len(source.height), device=rows.device, dtype=torch.long)
        self.lookup[rows] = torch.arange(len(rows), device=rows.device)
        self.origin, self.forward, self.away, self.pull = origin, forward, away, pull
        self.offset = torch.zeros_like(away) if offset is None else offset

    def __getattr__(self, name):
        return getattr(self.source, name)

    def clear(self, rows, poses, *, sampling_margin=0.):
        result = self.source.clear(rows, poses, sampling_margin=sampling_margin)
        return result & self._allowed_side(rows, poses)

    def clear_pairs(self, rows, poses, *, sampling_margin=0.):
        pairs, strict = self.source.clear_pairs(rows, poses, sampling_margin=sampling_margin)
        return pairs, strict & self._allowed_side(rows, poses)

    def _allowed_side(self, rows, poses):
        owner = self.lookup[rows]
        relative = poses[:, :2] - self.origin[owner, :2]
        forward = self.forward[owner, :2]
        tangent = torch.stack((-forward[:, 1], forward[:, 0]), -1)
        depth = (relative * forward).sum(-1)
        side = (relative * tangent).sum(-1) * self.away[owner]
        baseline = torch.minimum(self.offset[owner]*self.away[owner], torch.zeros_like(side))
        return self.pull[owner] | (depth <= 0.) | (side >= baseline-1e-6)


@planning_precision
def select_traversal_goal(middle_checker, rows, plane_origin, forward, away_sign,
                          pull, seeds, *, lateral_offset=None, excluded=None):
    """One endpoint contract for runtime planning and asset candidate audits."""
    goals, sides = traversal_candidates(middle_checker.corners[rows], plane_origin,
                                       forward, away_sign, lateral_offset=lateral_offset)
    owners = rows[:, None].expand(goals.shape[:2])
    feasible = middle_checker.clear(owners.reshape(-1), goals.reshape(-1, 3)).reshape(goals.shape[:2])
    feasible &= pull[:, None] | (sides == 0)[None] | (sides[None] == away_sign[:, None])
    if excluded is not None:
        feasible &= ~excluded
    choice, available = choose_traversal_goal(feasible, sides, away_sign, pull, seeds)
    goal = goals[torch.arange(len(rows), device=rows.device), choice]
    return goal, goals, feasible, available, choice


@planning_precision
def narrow_traversal_detours(checker, rows, start, goal):
    """Certify small lateral bypasses missed by the coarse local/roadmap search.

    This is a last fallback: keep the selected endpoint, initial heading while
    translating, complete turn sweeps, and every existing collision predicate.
    """
    routes = goal[:, None].expand(-1, 4, -1).clone()
    found = torch.zeros(len(rows), device=rows.device, dtype=torch.bool)
    delta = goal[:, :2]-start[:, :2]
    heading = torch.atan2(delta[:, 1], delta[:, 0])
    tangent = torch.stack((-heading.sin(), heading.cos()), -1)
    for distance in (.025, .05, .075, .10, .15, .20):
        for sign in (1., -1.):
            active = torch.where(~found)[0]
            if not len(active):
                return routes, found
            route = goal[active, None].expand(-1, 4, -1).clone()
            shift = tangent[active]*(sign*distance)
            route[:, 0] = start[active]
            route[:, 0, :2] += shift
            route[:, 1, :2] += shift
            route[:, 1:3, 2] = start[active, None, 2]
            valid = route_is_clear(checker, rows[active], start[active], route)
            accepted = active[valid]
            routes[accepted] = route[valid]
            found[accepted] = True
    return routes, found


@planning_precision
def plan_traversal(checker, middle_checker, rows, start, plane_origin, forward,
                   away_sign, pull, seeds, *, lateral_offset=None, frame_points=None, body_mask=None,
                   route_acceptor=None, excluded=None):
    """Select a valid target, then reuse the shared SE(2) route planners."""
    goal, goals, feasible, available, choice = select_traversal_goal(
        middle_checker, rows, plane_origin, forward, away_sign, pull, seeds,
        lateral_offset=lateral_offset, excluded=excluded)
    checker = _PassageSide(checker, rows, plane_origin, forward, away_sign, pull, lateral_offset)
    routes = goal[:, None].expand(-1, 64, -1).clone()
    found = torch.zeros_like(available)
    ray_detail = {}
    active = torch.where(available)[0]
    if len(active):
        local, valid, _ = plan_pose_routes(checker, rows[active], start[active], goal[active])
        routes[active, :4] = local
        found[active] = valid
        pending = active[~valid]
        if len(pending):
            detour, valid = search_pose_routes(
                checker, rows[pending], start[pending], goal[pending],
                goal_candidates=goals[pending], goal_candidate_mask=feasible[pending])
            routes[pending] = detour
            found[pending] = valid
        # The existing detours move 40/80cm, which can cross a jamb even when
        # a 5cm bypass of the handle is legal. Do not replace successful paths.
        pending = active[~found[active]]
        if len(pending):
            detour, valid = narrow_traversal_detours(
                checker, rows[pending], start[pending], goal[pending])
            accepted = pending[valid]
            routes[accepted] = goal[accepted, None]
            routes[accepted, :4] = detour[valid]
            found[accepted] = True
        ray_detail = {}
        optimized = torch.where(found)[0]
        if frame_points is not None and body_mask is not None and len(optimized):
            from gr00t.rl.auto_open.traversal_cost import FrameRayCost, improve_traversal_routes
            objective = FrameRayCost(checker.corners[rows[optimized]], body_mask,
                                     frame_points[optimized], forward[optimized], start[optimized])
            previous, _ = objective.score(torch.arange(len(optimized), device=rows.device),
                                           start[optimized], routes[optimized])
            better, metrics = improve_traversal_routes(checker, rows[optimized],
                start[optimized], routes[optimized], objective)
            routes[optimized] = better
            for name, value in dict(ray_path_cost_before=previous, **metrics).items():
                full = start.new_full((len(rows),), float('nan'))
                full[optimized] = value
                ray_detail[name] = full
            ray_detail['frame_ray_origins_world_xy'] = frame_points
            ray_detail['quadruped_cost_collider_count'] = int(body_mask.sum())
        # Search can select another goal. Check the published endpoint and path.
        routes = command_tensor(routes).to(start)
        goal = routes[:, -1]
        accepted = torch.where(found)[0]
        if len(accepted):
            found[accepted] &= middle_checker.clear(rows[accepted], goal[accepted])
            corners = rotate_z(middle_checker.corners[rows[accepted]], goal[accepted, None, None, 2])
            corners += torch.cat((goal[accepted, :2], middle_checker.height[rows[accepted], None]), -1)[:, None, None]
            found[accepted] &= crossing_clearance(corners, plane_origin[accepted], forward[accepted]) >= EXIT_GOAL_CLEARANCE_M
            found[accepted] &= route_is_clear(checker, rows[accepted], start[accepted], routes[accepted])
    choice = (goals-goal[:, None]).abs().amax(-1).argmin(-1)
    if route_acceptor is not None:
        selected = torch.where(found)[0]
        if len(selected):
            found[selected] &= route_acceptor(rows[selected], goal[selected], routes[selected])
    return goal, routes, found, dict(candidate_feasible=feasible,
                                    endpoint_available=available, selected_candidate=choice, **ray_detail)
